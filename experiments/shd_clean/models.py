"""In-house small SNN family for SHD, written from PyTorch tensors only.

All state lives in integer units of the RTL processing element
(hardware/compute/lif_neuron_pe.v): threshold THR = 64, hard reset to 0,
leak v - (v >>> k) with k = 3 in the stock PE. The same equations run in two
numeric modes:

* float mode : shifts are real divisions, no rounding, no wrap. Used for the
               first training phase.
* int mode   : every quantity is an integer held in a float32 tensor
               (exact below 2^24). Weights are rounded to the integer grid,
               shifts are floor divisions (arithmetic shift right), state and
               synaptic sums wrap at 16 bits like the PE datapath. Rounding
               uses straight-through estimators, so the training forward pass
               in int mode is bit-identical to the integer inference path in
               intsim.py (checked by tests/test_shd_clean_intexact.py).

Mechanisms (each one can be switched off for ablations):

1. ShiftAdapt neuron. Per-neuron learnable leak shift k_v (RTL extension:
   one 3-bit field per neuron; k_v = 3 everywhere reproduces the stock PE),
   plus an integer adaptation state w with its own shift leak k_w, a
   membrane coupling A (int8, scaled by 2^-8) and a spike increment B
   (int8). With A > 0 the (v, w) pair is a damped resonator, which gives
   frequency selectivity at no multiplier cost beyond one 8x16 product per
   neuron per step.
       v' = v - (v >>> k_v) + I - w
       z  = [v' >= 64];  v = 0 if z else v'        (PE hard reset)
       w  = w - (w >>> k_w) + ((A * v) >>> 8) + B * z
   Shifts are relaxed to continuous exponents in float mode and rounded with
   a straight-through estimator in int mode, so k_v and k_w stay learnable
   after quantization.
2. Spread-annealed synaptic delays. Each feed-forward synapse (c -> h) has
   an integer delay d in [0, D). During training the delay is a Gaussian
   bump over the D taps whose width sigma anneals from D/2 to ~0, so the
   position receives gradient from every tap the bump covers (the earlier
   v20/v22 linear-interpolation delays only saw adjacent taps and did not
   move). At the end of the anneal the bump collapses to a single tap and
   the layer is exactly an integer delay line. The whole feed-forward
   current of a layer is one conv1d over time, computed outside the
   recurrent loop.
3. Heterogeneous shift initialisation (HSI): k_v and k_w are drawn from
   fast/medium/slow bands per neuron (the integer analogue of the v17 HPI
   idea) instead of one shared value.
4. Recurrence: dense int8 recurrent matrix inside each hidden layer.
5. Readout: non-spiking integer leaky integrators o = o - (o >>> k_o) + W z;
   the class score is the sum of o over time (argmax is integer exact).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

THR = 64.0                 # RTL THRESHOLD
STOCK_LEAK_SHIFT = 3       # RTL LEAK_SHIFT
W_SCALE = 64.0             # weight integer units per threshold unit
A_SHIFT = 8                # coupling A is applied as (A * v) >>> A_SHIFT
N_CLASSES = 20


# ---------------------------------------------------------------------------
# Straight-through integer helpers
# ---------------------------------------------------------------------------

def _ste(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + (y - x).detach()


def floor_ste(x: torch.Tensor) -> torch.Tensor:
    return _ste(x, torch.floor(x))


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return _ste(x, torch.round(x))


def wrap16(x: torch.Tensor) -> torch.Tensor:
    return _ste(x, torch.remainder(x + 32768.0, 65536.0) - 32768.0)


def wrap_bits(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Two's-complement wrap-around at `bits` bits (16 = the PE datapath).
    Exactness in float32 needs |A * v| < 2^24, so bits <= 18 with int8 A."""
    half = float(2 ** (bits - 1))
    return _ste(x, torch.remainder(x + half, 2.0 * half) - half)


class SpikeFn(torch.autograd.Function):
    """Heaviside forward; scaled fast-sigmoid surrogate backward.

    The argument is (v' - THR) / THR so the surrogate width is defined in
    threshold units regardless of the integer scale.
    """

    slope = 5.0

    @staticmethod
    def forward(ctx, x):  # type: ignore[override]
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        k = SpikeFn.slope
        return g / (1.0 + k * x.abs()) ** 2


spike = SpikeFn.apply


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class NetConfig:
    n_in: int = 140
    hidden: List[int] = field(default_factory=lambda: [128])
    neuron: str = "adapt"          # 'rtl' (stock PE), 'shift' (learned k_v), 'adapt' (ShiftAdapt)
    recurrent: bool = True
    delays: bool = True            # spread-annealed per-synapse feed-forward delays
    max_delay: int = 25            # taps (time bins)
    hsi: bool = True               # heterogeneous shift init
    reset: str = "hard"            # 'hard' (PE) or 'soft' (subtract THR)
    w_bits: int = 8
    readout_shift: float = 4.0     # initial k_o
    learn_readout_shift: bool = True
    sum_start: int = 0
    dropout: float = 0.0
    readout_loss: str = "sum"      # 'sum' or 'softmax_sum' (training loss only, see ShdNet.forward)
    state_bits: int = 16           # width of the wrapped integer state and currents (PE: 16)
    kv_range: Tuple[float, float] = (1.0, 7.0)
    kw_range: Tuple[float, float] = (1.0, 9.0)

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["kv_range"] = list(self.kv_range)
        d["kw_range"] = list(self.kw_range)
        return d


# ---------------------------------------------------------------------------
# Quantized weight helper
# ---------------------------------------------------------------------------

class QWeight(nn.Module):
    """Weight stored in threshold units; exposes it in integer units.

    Integer grid: w_int = clamp(round(w * 64 / 2^s), qmin, qmax) * 2^s with
    a per-tensor power-of-two step 2^s (s = 0 for INT8, chosen at the switch
    to int mode for narrower widths).
    """

    def __init__(self, shape: Tuple[int, ...], init: torch.Tensor, bits: int) -> None:
        super().__init__()
        self.w = nn.Parameter(init.reshape(shape).clone())
        self.bits = bits
        self.register_buffer("step_shift", torch.zeros((), dtype=torch.float32))

    @property
    def qmax(self) -> int:
        return 2 ** (self.bits - 1) - 1

    @property
    def qmin(self) -> int:
        return -(2 ** (self.bits - 1))

    def calibrate(self) -> None:
        """Pick the smallest power-of-two step covering 99.9% of |w|."""
        with torch.no_grad():
            a = torch.quantile(self.w.detach().abs().flatten().float(), 0.999).item() * W_SCALE
            s = 0
            while a / (2 ** s) > self.qmax and s < 8:
                s += 1
            self.step_shift.fill_(float(s))

    def forward(self, int_mode: bool) -> torch.Tensor:
        step = 2.0 ** self.step_shift
        lo = self.qmin * step / W_SCALE
        hi = self.qmax * step / W_SCALE
        w = torch.clamp(self.w, lo, hi) * W_SCALE  # integer units, continuous
        if int_mode:
            w = round_ste(w / step) * step
        return w

    def integer(self) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(True).round().to(torch.int64)


def _bounded(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(raw)


def _inv_bounded(val: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    frac = ((val - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
    return torch.log(frac / (1 - frac))


# ---------------------------------------------------------------------------
# Feed-forward synapses with optional spread-annealed delays
# ---------------------------------------------------------------------------

class DelaySynapses(nn.Module):
    def __init__(self, n_in: int, n_out: int, cfg: NetConfig, gain: float) -> None:
        super().__init__()
        bound = gain * math.sqrt(6.0 / (n_in + n_out))
        self.weight = QWeight((n_out, n_in), torch.empty(n_out, n_in).uniform_(-bound, bound), cfg.w_bits)
        self.use_delays = cfg.delays
        self.D = cfg.max_delay if cfg.delays else 1
        if cfg.delays:
            # positions uniform over the window; sigma is a schedule, not a parameter
            self.pos = nn.Parameter(torch.rand(n_out, n_in) * (self.D - 1))
        self.sigma = float(self.D) / 2.0  # schedule value (plain float: no device sync)
        self.hard = False  # True: exact integer delays (forward), STE to positions

    def delays_int(self) -> torch.Tensor:
        with torch.no_grad():
            return self.pos.clamp(0, self.D - 1).round().to(torch.int64)

    def kernel(self, int_mode: bool) -> torch.Tensor:
        w = self.weight(int_mode)  # (O, I) integer units
        if not self.use_delays:
            return w.unsqueeze(-1)
        taps = torch.arange(self.D, device=w.device, dtype=w.dtype)
        p = self.pos.clamp(0, self.D - 1).unsqueeze(-1)
        if self.hard or int_mode:
            soft = torch.exp(-0.5 * ((taps - p) / max(self.sigma, 0.5)) ** 2)
            soft = soft / soft.sum(-1, keepdim=True)
            hard = (taps == p.round()).to(w.dtype)
            g = _ste(soft, hard)
        else:
            s = max(self.sigma, 1e-3)
            g = torch.exp(-0.5 * ((taps - p) / s) ** 2)
            g = g / g.sum(-1, keepdim=True).clamp_min(1e-12)
        return w.unsqueeze(-1) * g  # (O, I, D): tap k means delay k

    def forward(self, x: torch.Tensor, int_mode: bool) -> torch.Tensor:
        """x: (B, T, I) -> current (B, T, O) in integer units."""
        k = self.kernel(int_mode)
        if k.shape[-1] == 1:
            return torch.matmul(x, k.squeeze(-1).t())
        xt = x.transpose(1, 2)                       # (B, I, T)
        xt = F.pad(xt, (self.D - 1, 0))
        out = F.conv1d(xt, k.flip(-1))               # causal: out[t] = sum_k k[k] x[t-k]
        return out.transpose(1, 2)


# ---------------------------------------------------------------------------
# Hidden layer
# ---------------------------------------------------------------------------

class SpikingLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, cfg: NetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n = n_out
        self.ff = DelaySynapses(n_in, n_out, cfg, gain=1.0)
        if cfg.recurrent:
            q = torch.empty(n_out, n_out)
            nn.init.orthogonal_(q)
            self.rec = QWeight((n_out, n_out), q * 0.5, cfg.w_bits)
        else:
            self.rec = None
        n = n_out
        if cfg.hsi:
            band = torch.arange(n) % 3
            kv0 = torch.tensor([2.0, 3.0, 5.0])[band] + 0.3 * torch.randn(n)
            kw0 = torch.tensor([3.0, 5.0, 7.0])[band] + 0.3 * torch.randn(n)
        else:
            kv0 = torch.full((n,), float(STOCK_LEAK_SHIFT))
            kw0 = torch.full((n,), 5.0)
        if cfg.neuron == "rtl":
            kv0 = torch.full((n,), float(STOCK_LEAK_SHIFT))
        self.kv_raw = nn.Parameter(_inv_bounded(kv0, *cfg.kv_range), requires_grad=cfg.neuron != "rtl")
        if cfg.neuron == "adapt":
            self.kw_raw = nn.Parameter(_inv_bounded(kw0, *cfg.kw_range))
            # A in int units of 2^-8 per step, B in membrane integer units
            self.a = nn.Parameter(torch.rand(n) * 8.0)
            self.b = nn.Parameter(torch.rand(n) * 16.0)

    def kv(self) -> torch.Tensor:
        return _bounded(self.kv_raw, *self.cfg.kv_range)

    def kw(self) -> torch.Tensor:
        return _bounded(self.kw_raw, *self.cfg.kw_range)

    def coeffs(self, int_mode: bool) -> Dict[str, torch.Tensor]:
        c: Dict[str, torch.Tensor] = {}
        kv = self.kv()
        c["kv"] = round_ste(kv) if int_mode else kv
        if self.cfg.neuron == "adapt":
            kw = self.kw()
            a = self.a.clamp(-128, 127)
            b = self.b.clamp(-128, 127)
            if int_mode:
                kw, a, b = round_ste(kw), round_ste(a), round_ste(b)
            c["kw"], c["a"], c["b"] = kw, a, b
        return c

    def forward(self, x: torch.Tensor, int_mode: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, n_in) -> spikes (B, T, n_out), spike count per sample."""
        cfg = self.cfg
        cur = self.ff(x, int_mode)                     # (B, T, H)
        if int_mode:
            # conv/matmul kernels may use Winograd/FFT paths: the exact sum is
            # an integer, so rounding removes any sub-0.5 float error.
            cur = wrap_bits(round_ste(cur), cfg.state_bits)
        bsz, t_len, h = cur.shape
        c = self.coeffs(int_mode)
        inv_kv = 2.0 ** (-c["kv"])
        rec_w = self.rec(int_mode).t() if self.rec is not None else None
        if cfg.neuron == "adapt":
            inv_kw = 2.0 ** (-c["kw"])
            a, b = c["a"], c["b"]
        v = torch.zeros(bsz, h, device=x.device, dtype=cur.dtype)
        w = torch.zeros_like(v)
        z = torch.zeros_like(v)
        outs = []
        for t in range(t_len):
            i_t = cur[:, t]
            if rec_w is not None:
                r = z @ rec_w
                i_t = wrap_bits(i_t + round_ste(r), cfg.state_bits) if int_mode else i_t + r
            if int_mode:
                leak = floor_ste(v * inv_kv)
            else:
                leak = v * inv_kv
            v_new = v - leak + i_t
            if cfg.neuron == "adapt":
                v_new = v_new - w
            if int_mode:
                v_new = wrap_bits(v_new, cfg.state_bits)
            z = spike((v_new - THR) / THR)
            if cfg.reset == "hard":
                v = v_new * (1.0 - z.detach())
            else:
                v = v_new - THR * z.detach()
            if cfg.neuron == "adapt":
                if int_mode:
                    w = w - floor_ste(w * inv_kw) + floor_ste(a * v * (2.0 ** -A_SHIFT)) + b * z
                    w = wrap_bits(w, cfg.state_bits)
                else:
                    w = w - w * inv_kw + a * v * (2.0 ** -A_SHIFT) + b * z
            outs.append(z)
        s = torch.stack(outs, dim=1)
        return s, s.sum(dim=(1, 2))


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class ShdNet(nn.Module):
    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        layers = []
        n_prev = cfg.n_in
        for h in cfg.hidden:
            layers.append(SpikingLayer(n_prev, h, cfg))
            n_prev = h
        self.layers = nn.ModuleList(layers)
        bound = math.sqrt(6.0 / (n_prev + N_CLASSES))
        self.out_w = QWeight((N_CLASSES, n_prev), torch.empty(N_CLASSES, n_prev).uniform_(-bound, bound), cfg.w_bits)
        self.ko_raw = nn.Parameter(_inv_bounded(torch.full((N_CLASSES,), cfg.readout_shift), 1.0, 8.0),
                                   requires_grad=cfg.learn_readout_shift)
        self.log_temp = nn.Parameter(torch.tensor(math.log(2.0)))  # training-only logit scale
        self.int_mode = False
        self.last_rates: List[float] = []

    # -- delay schedule ----------------------------------------------------
    def delay_modules(self) -> List[DelaySynapses]:
        return [l.ff for l in self.layers if l.ff.use_delays]

    def set_sigma(self, sigma: float) -> None:
        for m in self.delay_modules():
            m.sigma = float(sigma)

    def set_int_mode(self, on: bool) -> None:
        self.int_mode = on
        if on:
            for m in self.modules():
                if isinstance(m, QWeight) and m.bits < 8:
                    m.calibrate()

    def ko(self) -> torch.Tensor:
        return _bounded(self.ko_raw, 1.0, 8.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x: (B, T, C) counts. Returns (logits for CE, stats)."""
        im = self.int_mode
        h = x
        counts = []
        for layer in self.layers:
            h, cnt = layer(h, im)
            counts.append(cnt)
            if self.training and self.cfg.dropout > 0:
                h = F.dropout(h, self.cfg.dropout)
        wo = self.out_w(im)                                   # (20, H)
        ro = torch.matmul(h, wo.t())                          # (B, T, 20)
        ko = round_ste(self.ko()) if im else self.ko()
        if im:
            # readout accumulators are wide (32-bit) in hardware; float64 keeps
            # the training-time sums exact
            ro = round_ste(ro).double()
            ko = ko.double()
        inv_ko = 2.0 ** (-ko)
        o = torch.zeros(x.shape[0], N_CLASSES, device=x.device, dtype=ro.dtype)
        score = torch.zeros_like(o)
        soft = self.cfg.readout_loss == "softmax_sum"
        if soft:
            sm = torch.zeros(x.shape[0], N_CLASSES, device=x.device, dtype=torch.float32)
            o_scale = (inv_ko / THR).float() * self.log_temp.exp()
        for t in range(ro.shape[1]):
            leak = floor_ste(o * inv_ko) if im else o * inv_ko
            o = o - leak + ro[:, t]
            if t >= self.cfg.sum_start:
                score = score + o
                if soft:
                    sm = sm + F.softmax(o.float() * o_scale, dim=1)
        n_steps = ro.shape[1] - self.cfg.sum_start
        if soft:
            # SE-adLIF style: CE on the time-averaged per-step class probabilities;
            # the prediction stays argmax of the integer score
            logits = torch.log(sm / n_steps + 1e-8)
            return logits, {"score": score, "spike_counts": torch.stack(counts, 1)}
        # normalise by the integrator DC gain 2^ko so the logit scale does not
        # depend on the readout time constant (argmax is unaffected)
        logits = (score * inv_ko / (n_steps * THR)).float() * self.log_temp.exp()
        stats = {"score": score, "spike_counts": torch.stack(counts, 1)}
        return logits, stats

    # -- bookkeeping --------------------------------------------------------
    def n_params_inference(self) -> Dict[str, int]:
        """Parameters needed at inference (training-only temperature excluded)."""
        d: Dict[str, int] = {}
        for i, l in enumerate(self.layers):
            d[f"l{i}_ff_weights"] = l.ff.weight.w.numel()
            if l.ff.use_delays:
                d[f"l{i}_ff_delays"] = l.ff.pos.numel()
            if l.rec is not None:
                d[f"l{i}_rec_weights"] = l.rec.w.numel()
            d[f"l{i}_neuron_params"] = l.n * (1 if self.cfg.neuron != "adapt" else 4)
        d["readout_weights"] = self.out_w.w.numel()
        d["readout_shifts"] = N_CLASSES
        d["total"] = sum(d.values())
        return d

    def weight_memory_bits(self) -> int:
        bits = 0
        for i, l in enumerate(self.layers):
            bits += l.ff.weight.w.numel() * self.cfg.w_bits
            if l.ff.use_delays:
                bits += l.ff.pos.numel() * max(1, math.ceil(math.log2(l.ff.D)))
            if l.rec is not None:
                bits += l.rec.w.numel() * self.cfg.w_bits
            bits += l.n * (3 + (4 + 8 + 8 if self.cfg.neuron == "adapt" else 0))
        bits += self.out_w.w.numel() * self.cfg.w_bits + N_CLASSES * 3
        return bits
