# Copied unchanged below this header from the SpikeGated-FlashAttention project (same owner),
# branch research/sgfa-sota, experiments/shd_attn/model.py at commit 4f64252, so that its
# spiking self-attention backbone can be trained in the shd_sota clean pipeline.
"""Spiking attention models for SHD and an exact executed-operation counter.

Three attention cores share one block layout (membrane shortcut, every linear
layer is fed by binary spikes, so its cost is countable per event):

  ssa   Spikformer-style spiking self-attention (Zhou et al., ICLR 2023),
        made causal and windowed for streaming: S[t, j] = Q_t . K_{t-j},
        out_t = sum_j S[t, j] V_{t-j}, j < W; then BN and LIF. No softmax.
  sdsa  Spike-driven self-attention (Yao et al., NeurIPS 2023), causal
        windowed form: A_t = sum_{j<W} K_{t-j} * V_{t-j} (Hadamard), then
        a spiking neuron, out_t = Q_t AND SN(A_t). Linear in W.
  sgfa  the ssa core executed by the SG-FA engine: scores and outputs are
        updated incrementally from the step-to-step change of Q (delta
        coding), each row (token step) takes the cheaper of event-driven and
        delta execution (spike gate), and every linear layer integrates
        W * (x_t - x_{t-1}) into a held pre-activation. Training adds a
        delta-friendliness loss on all spike tensors that feed a linear layer
        or the core, so that masks change rarely between steps.

`count_ops` returns, per sample, the accumulate operations an event-driven
engine executes in three modes (event, delta, gated). All three produce the
same outputs bit for bit (integer arithmetic on binary spikes; see
tests/test_shd_attn_ops.py for the equivalence check of the incremental core).
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn


class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (1.0 + (math.pi * x) ** 2)


spike = _Spike.apply


class _LIFFn(torch.autograd.Function):
    """Fused LIF with hand-written BPTT; same gradients as the autograd loop
    (atan surrogate, gradient through the soft reset), fewer kernel launches."""

    @staticmethod
    def forward(ctx, i, beta):
        v = torch.zeros_like(i[:, 0])
        vs = torch.empty_like(i)
        ss = torch.empty_like(i)
        for t in range(i.shape[1]):
            v = beta * v + i[:, t]
            s = (v > 1.0).to(i.dtype)
            vs[:, t] = v
            ss[:, t] = s
            v = v - s
        ctx.save_for_backward(vs, ss, beta)
        return ss

    @staticmethod
    def backward(ctx, gs):
        vs, ss, beta = ctx.saved_tensors
        sp = 1.0 / (1.0 + (math.pi * (vs - 1.0)) ** 2)
        a_coef = 1.0 - sp
        gi = torch.empty_like(vs)
        g = torch.zeros_like(vs[:, 0])
        for t in range(vs.shape[1] - 1, -1, -1):
            g = gs[:, t] * sp[:, t] + (beta * g) * a_coef[:, t]
            gi[:, t] = g
        vp_prev = torch.cat([torch.zeros_like(vs[:, :1]), (vs - ss)[:, :-1]], 1)
        gbeta = (gi * vp_prev).sum((0, 1))
        return gi, gbeta


class LIF(nn.Module):
    """Leaky integrate-and-fire, per-channel learnable leak, soft reset."""

    fused = True

    def __init__(self, c: int, beta0: float = 0.9):
        super().__init__()
        self.logit = nn.Parameter(torch.full((c,), math.log(beta0 / (1 - beta0))))

    def forward(self, i: torch.Tensor) -> torch.Tensor:  # (B, T, C)
        beta = torch.sigmoid(self.logit)
        if LIF.fused:
            return _LIFFn.apply(i, beta)
        v = torch.zeros_like(i[:, 0])
        out = []
        for t in range(i.shape[1]):
            v = beta * v + i[:, t]
            s = spike(v - 1.0)
            v = v - s
            out.append(s)
        return torch.stack(out, 1)


class BN(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x):
        b, t, c = x.shape
        return self.bn(x.reshape(b * t, c)).reshape(b, t, c)


def shift(x: torch.Tensor, j: int) -> torch.Tensor:
    """x delayed by j steps along dim 1 (zeros before the start)."""
    if j == 0:
        return x
    return torch.cat([torch.zeros_like(x[:, :j]), x[:, : x.shape[1] - j]], 1)


def ssa_core(q, k, v, heads: int, win: int):
    """q, k, v: (B, T, D) binary. Returns out (B, T, D) and scores (B, T, W, H)."""
    b, t, d = q.shape
    dh = d // heads
    qh, kh, vh = (z.reshape(b, t, heads, dh) for z in (q, k, v))
    out = torch.zeros_like(qh)
    scores = []
    for j in range(win):
        s = (qh * shift(kh, j)).sum(-1)  # (B, T, H)
        out = out + s.unsqueeze(-1) * shift(vh, j)
        scores.append(s)
    return out.reshape(b, t, d), torch.stack(scores, 2)


def sdsa_acc(k, v, win: int):
    kv = k * v
    a = torch.zeros_like(kv)
    for j in range(win):
        a = a + shift(kv, j)
    return a


class Block(nn.Module):
    def __init__(self, d: int, heads: int, win: int, core: str, mlp_ratio: int = 2, drop: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(drop)  # training only; evaluation and op counts see binary spikes
        self.d, self.heads, self.win, self.core = d, heads, win, core
        self.lif_in = LIF(d)
        self.wq, self.wk, self.wv = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.bq, self.bk, self.bv = BN(d), BN(d), BN(d)
        self.lq, self.lk, self.lv = LIF(d), LIF(d), LIF(d)
        if core in ("ssa", "sgfa"):
            self.ba = BN(d)
        else:
            self.ba = None
            self.a_thr = nn.Parameter(torch.tensor(0.5))
        self.la = LIF(d)
        self.wo = nn.Linear(d, d, bias=False)
        self.bo = BN(d)
        self.lif_m = LIF(d)
        self.w1 = nn.Linear(d, mlp_ratio * d, bias=False)
        self.b1 = BN(mlp_ratio * d)
        self.l1 = LIF(mlp_ratio * d)
        self.w2 = nn.Linear(mlp_ratio * d, d, bias=False)
        self.b2 = BN(d)

    def forward(self, h, rec: Dict[str, torch.Tensor] | None, tag: str):
        x = self.lif_in(h)
        xd = self.drop(x)
        q = self.lq(self.bq(self.wq(xd)))
        k = self.lk(self.bk(self.wk(xd)))
        v = self.lv(self.bv(self.wv(xd)))
        if self.core in ("ssa", "sgfa"):
            a, _ = ssa_core(q, k, v, self.heads, self.win)
            sa = self.la(self.ba(a))
        else:
            acc = sdsa_acc(k, v, self.win)
            sa = q * self.la(acc * self.a_thr.abs() * 2.0 / max(self.win, 1))
        h = h + self.bo(self.wo(sa))
        x2 = self.lif_m(h)
        m = self.l1(self.b1(self.w1(self.drop(x2))))
        h = h + self.b2(self.w2(self.drop(m)))
        if rec is not None:
            rec[f"{tag}.x"] = x
            rec[f"{tag}.q"] = q
            rec[f"{tag}.k"] = k
            rec[f"{tag}.v"] = v
            rec[f"{tag}.sa"] = sa
            rec[f"{tag}.x2"] = x2
            rec[f"{tag}.m"] = m
        return h


class SpikingAttnNet(nn.Module):
    def __init__(self, n_in: int = 140, d: int = 128, heads: int = 4, win: int = 16,
                 depth: int = 1, core: str = "ssa", n_cls: int = 20, drop: float = 0.0):
        super().__init__()
        self.cfg = dict(n_in=n_in, d=d, heads=heads, win=win, depth=depth, core=core, n_cls=n_cls)
        self.w_in = nn.Linear(n_in, d, bias=False)
        self.b_in = BN(d)
        self.blocks = nn.ModuleList(Block(d, heads, win, core, drop=drop) for _ in range(depth))
        self.drop = nn.Dropout(drop)
        self.lif_out = LIF(d)
        self.readout = nn.Linear(d, n_cls)

    def forward(self, x, rec: Dict[str, torch.Tensor] | None = None):
        h = self.b_in(self.w_in(x))
        for i, blk in enumerate(self.blocks):
            h = blk(h, rec, f"b{i}")
        s = self.lif_out(h)
        if rec is not None:
            rec["in"] = x
            rec["out"] = s
        return self.readout(self.drop(s)).mean(1)


# ---------------------------------------------------------------------------
# Regularizers
# ---------------------------------------------------------------------------

REG_KEYS = ("x", "q", "k", "v", "sa", "x2", "m")


def spike_terms(rec: Dict[str, torch.Tensor]):
    """Mean firing rate and mean step-to-step change rate over regularized tensors."""
    rates, deltas = [], []
    for key, s in rec.items():
        if key.split(".")[-1] in REG_KEYS or key == "out":
            rates.append(s.mean())
            deltas.append((s - shift(s, 1)).abs().mean())
    return torch.stack(rates).mean(), torch.stack(deltas).mean()


# ---------------------------------------------------------------------------
# Executed-operation counter (accumulates per sample; neuron updates separate)
# ---------------------------------------------------------------------------

def _nnz(x):  # (B, T, C) -> (B, T)
    return (x != 0).sum(-1).to(torch.float64)


def _lin(x, dout):
    ev = _nnz(x) * dout
    de = _nnz(x - shift(x, 1)) * dout
    return ev, de


def _ssa_core_ops(q, k, v, heads, win):
    """Event-driven and incremental (delta) op counts of the windowed SSA core."""
    b, t, d = q.shape
    dh = d // heads
    qh, kh, vh = (z.reshape(b, t, heads, dh) for z in (q, k, v))
    nq = (qh != 0).sum(-1).double()                       # (B, T, H)
    ndq = ((qh - shift(qh, 1)) != 0).sum(-1).double()     # (B, T, H)
    nv = (vh != 0).sum(-1).double()                       # (B, T, H)
    tt = torch.arange(t, device=q.device)
    weff = torch.clamp(tt + 1, max=win).double().view(1, t, 1)
    ev_score = (nq * weff).sum(-1)
    de_score = (ndq * (weff - 1) + nq).sum(-1)
    ev_out = torch.zeros(b, t, dtype=torch.float64, device=q.device)
    de_out = torch.zeros_like(ev_out)
    s_prev_last = None
    scores = []
    for j in range(win):
        scores.append((qh * shift(kh, j)).sum(-1))       # (B, T, H)
    for j in range(win):
        s = scores[j]
        nvj = shift(nv, j)
        valid = (tt >= j).view(1, t, 1)
        ev_out += ((s != 0) & valid).double().mul(nvj).sum(-1)
        if j == 0:
            de_out += ((s != 0)).double().mul(nvj).sum(-1)
        else:
            ds = s - shift(scores[j - 1], 1)
            de_out += ((ds != 0) & valid).double().mul(nvj).sum(-1)
    # removal of the entry that leaves the window: s_{t-1, W-1} V_{t-W}
    s_last_prev = shift(scores[win - 1], 1)
    nv_w = shift(nv, win)
    de_out += ((s_last_prev != 0) & (tt >= win).view(1, t, 1)).double().mul(nv_w).sum(-1)
    return ev_score + ev_out, de_score + de_out


def _sdsa_core_ops(q, k, v, win):
    kv = k * v
    nk = _nnz(k)
    nkv = _nnz(kv)
    ev = nk + nkv + shift(nkv, win) + _nnz(q)
    return ev, ev.clone()


@torch.no_grad()
def count_ops(model: SpikingAttnNet, rec: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Per-sample executed accumulate counts by component and mode.

    Modes: 'event' (every nonzero input row element costs one accumulate per
    output), 'delta' (only changed elements cost, outputs held and updated),
    'gated' (per token step and per component, the cheaper of the two; this is
    the SG-FA spike gate). Neuron updates are reported separately ('neuron').
    """
    cfg = model.cfg
    d, heads, win = cfg["d"], cfg["heads"], cfg["win"]
    comp = {}
    comp["input"] = _lin(rec["in"], d)
    for i, blk in enumerate(model.blocks):
        p = f"b{i}"
        x = rec[f"{p}.x"]
        ev_qkv, de_qkv = _lin(x, 3 * d)
        comp[f"{p}.qkv_proj"] = (ev_qkv, de_qkv)
        if blk.core in ("ssa", "sgfa"):
            comp[f"{p}.core"] = _ssa_core_ops(rec[f"{p}.q"], rec[f"{p}.k"], rec[f"{p}.v"], heads, win)
        else:
            comp[f"{p}.core"] = _sdsa_core_ops(rec[f"{p}.q"], rec[f"{p}.k"], rec[f"{p}.v"], win)
        comp[f"{p}.o_proj"] = _lin(rec[f"{p}.sa"], d)
        comp[f"{p}.mlp1"] = _lin(rec[f"{p}.x2"], blk.w1.out_features)
        comp[f"{p}.mlp2"] = _lin(rec[f"{p}.m"], d)
    comp["readout"] = _lin(rec["out"], cfg["n_cls"])
    out = {}
    for name, (ev, de) in comp.items():
        out[f"{name}.event"] = ev.sum(1)
        out[f"{name}.delta"] = de.sum(1)
        out[f"{name}.gated"] = torch.minimum(ev, de).sum(1)
    # neuron updates: every LIF channel updates once per step
    n_lif = 0
    for mod in model.modules():
        if isinstance(mod, LIF):
            n_lif += mod.logit.numel()
    t = rec["in"].shape[1]
    out["neuron"] = torch.full_like(out["readout.event"], float(n_lif * t))
    return out


def summarize_ops(per_sample: Dict[str, torch.Tensor]) -> Dict[str, float]:
    res = {k: float(v.mean()) for k, v in per_sample.items()}
    for mode in ("event", "delta", "gated"):
        attn = sum(v for k, v in res.items() if k.endswith(f".{mode}") and
                   any(s in k for s in (".qkv_proj.", ".core.", ".o_proj.")))
        total = sum(v for k, v in res.items() if k.endswith(f".{mode}"))
        res[f"attention_block.{mode}"] = attn
        res[f"attention_core.{mode}"] = sum(v for k, v in res.items() if k.endswith(f".core.{mode}"))
        res[f"network_synaptic.{mode}"] = total
    return res
