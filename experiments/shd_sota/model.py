"""In-house delay + adaptive spiking network for SHD (branch research/esfa-sota).

Model family "DA-SNN" (delay-adaptive SNN):

* Synapses: every connection i -> j carries a weight w_ij and a learnable
  real-valued delay p_ij in [0, D-1] time steps. During training the delay is
  a normalised Gaussian bump over the D taps centred on p_ij whose width sigma
  is annealed from D/2 to sigma_min (the same idea as dilated convolutions
  with learnable spacings, implemented here from scratch as a dense
  (out, in, D) kernel applied by a causal conv1d). With --hard the bump is a
  one-hot tap at round(p_ij), which is the integer-delay deployable form.
* Neurons: LIF, or adaptive LIF discretised with the symplectic Euler scheme
  (membrane update first, adaptation current from the post-reset membrane).
  Per-neuron time constants and coupling (a, b) are learned and clamped.
  Optional recurrent weights per hidden layer.
* Readout: delayed synapses into 20 non-spiking leaky integrators; the
  per-step softmax is summed over time (as in the published delay papers).
* The spike nonlinearity uses a straight-through arctan surrogate so the
  neuron step is a plain elementwise function (scriptable, no custom
  autograd.Function).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 20


@dataclass
class NetConfig:
    n_in: int = 140
    hidden: List[int] = field(default_factory=lambda: [256, 256])
    neuron: str = "adlif"          # "lif" | "adlif"
    recurrent: List[bool] = field(default_factory=lambda: [False, False])
    max_delay: int = 25            # taps per synapse (D); delay range 0..D-1 steps
    readout_delay: bool = True
    dropout: float = 0.4
    batchnorm: bool = True
    surrogate_alpha: float = 5.0
    tau_u: Tuple[float, float] = (1.0, 2.5)     # in time steps (dt = 10 ms -> 10-25 ms)
    tau_w: Tuple[float, float] = (6.0, 30.0)    # in steps (60-300 ms)
    a_range: Tuple[float, float] = (-0.5, 2.0)
    b_range: Tuple[float, float] = (0.0, 2.0)
    lif_tau: float = 1.005         # steps; DCLS-style near-instant leak when neuron == "lif"
    tau_out: float = 1.005         # readout leak in steps (DCLS uses the LIF tau)
    sum_start: int = 0
    weight_gain: float = 1.0
    place_filters: int = 0         # > 0: first layer is a place-tied delay layer (see PlaceDelay)
    place_kernel: int = 12         # cochlear-place extent of each filter (input channels)
    place_stride: int = 4          # place stride; layer-1 width = place_filters * ceil(n_in / stride)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def spike_st(v: torch.Tensor, alpha: float) -> torch.Tensor:
    """Heaviside forward, arctan surrogate gradient (straight-through form)."""
    soft = torch.atan(v * (math.pi * alpha / 2.0)) / math.pi
    return (v > 0).to(v.dtype).detach() + soft - soft.detach()


class DelayLinear(nn.Module):
    """Dense synapses with one learnable delay per synapse, applied over time."""

    def __init__(self, n_in: int, n_out: int, max_delay: int, gain: float = 1.0):
        super().__init__()
        self.n_in, self.n_out, self.D = n_in, n_out, max_delay
        bound = gain / math.sqrt(n_in)
        self.weight = nn.Parameter(torch.empty(n_out, n_in).uniform_(-bound, bound))
        if max_delay > 1:
            self.pos = nn.Parameter(torch.empty(n_out, n_in).uniform_(0.0, max_delay - 1.0))
        else:
            self.register_parameter("pos", None)
        self.sigma = float(max_delay) / 2.0
        self.hard = False

    def clamp_(self) -> None:
        if self.pos is not None:
            with torch.no_grad():
                self.pos.clamp_(0.0, self.D - 1.0)

    def kernel(self) -> torch.Tensor:
        taps = torch.arange(self.D, device=self.weight.device, dtype=self.weight.dtype)
        if self.hard:
            g = F.one_hot(self.pos.detach().round().long().clamp(0, self.D - 1), self.D).to(self.weight.dtype)
        else:
            g = torch.exp(-0.5 * ((taps - self.pos.unsqueeze(-1)) / self.sigma) ** 2)
            g = g / (g.sum(-1, keepdim=True) + 1e-7)
        return self.weight.unsqueeze(-1) * g  # (out, in, D): tap d = delay of d steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C_in, T) -> (B, C_out, T); y[t] = sum_d k[d] x[t - d]."""
        if self.pos is None:
            return torch.einsum("oi,bit->bot", self.weight, x)
        k = self.kernel().flip(-1)
        return F.conv1d(F.pad(x, (self.D - 1, 0)), k)


class PlaceDelay(DelayLinear):
    """Place-tied delay synapses: weights and delays depend only on cochlear-place offset.

    Derivation (docs/SOTA_PUSH.md, section 5): in the SHD cochlea model the basilar
    membrane stiffness is S(x) = C0 exp(-alpha x) - a with constant mass m, so the
    resonance place is x(w) = -(1/alpha) ln((m w^2 + a) / C0). For w >> sqrt(a/m)
    (4 Hz or 133 Hz depending on the unit of a) a vocal-tract-length change w -> lambda w is, above a few hundred Hz, the translation
    x -> x - (2/alpha) ln(lambda), the same for every frequency. A layer whose
    synapse (weight, delay) depends only on the place offset k between input
    channel and filter centre commutes with that translation (up to the stride and
    the array ends), so the first hidden layer is speaker-VTL equivariant by
    construction instead of by augmentation. Shapes: weight/pos are (F, K); the
    output has F * P units, P = ceil(C / stride), unit index f * P + place.
    """

    def __init__(self, n_ch: int, n_filters: int, kernel: int, stride: int, max_delay: int, gain: float = 1.0,
                 in_filters: int = 1, groups: int = 1):
        assert in_filters % groups == 0 and n_filters % groups == 0
        super().__init__((in_filters // groups) * kernel, n_filters, max_delay, gain)
        self.n_ch, self.K, self.stride, self.F = n_ch, kernel, stride, n_filters
        self.F_in, self.groups = in_filters, groups
        self.P = (n_ch - 1) // stride + 1
        self.n_units = n_filters * self.P

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, F_in * C, T) -> (B, F * P, T);
        y[f, p, t] = sum_{g, k, d} w[f, g, k, d] x[g, p * s + k - K//2, t - d] (g over the filter's group)."""
        k = self.kernel().flip(-1) if self.pos is not None else self.weight.unsqueeze(-1)
        k = k.reshape(self.F, self.F_in // self.groups, self.K, -1)
        xp = F.pad(x.reshape(x.shape[0], self.F_in, self.n_ch, x.shape[-1]),
                   (self.D - 1, 0, self.K // 2, (self.K - 1) // 2))
        y = F.conv2d(xp, k, stride=(self.stride, 1), groups=self.groups)  # (B, F, P, T)
        return y.reshape(y.shape[0], self.F * self.P, y.shape[-1])


class SpikingLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, cfg: NetConfig, recurrent: bool, syn: Optional[nn.Module] = None):
        super().__init__()
        self.cfg = cfg
        self.syn = syn if syn is not None else DelayLinear(n_in, n_out, cfg.max_delay, cfg.weight_gain)
        # place-tied layers normalise per filter (shared over place) so the layer stays translation equivariant
        self.bn_groups = self.syn.F if isinstance(self.syn, PlaceDelay) else 0
        self.bn = (nn.BatchNorm1d(self.bn_groups or n_out) if cfg.batchnorm else None)
        self.rec = None
        if recurrent:
            self.rec = nn.Linear(n_out, n_out, bias=False)
            nn.init.orthogonal_(self.rec.weight, gain=0.5)
        self.adaptive = cfg.neuron == "adlif"
        if self.adaptive:
            self.tau_u = nn.Parameter(torch.empty(n_out).uniform_(*cfg.tau_u))
            self.tau_w = nn.Parameter(torch.empty(n_out).uniform_(*cfg.tau_w))
            self.a = nn.Parameter(torch.empty(n_out).uniform_(0.0, 1.0))
            self.b = nn.Parameter(torch.empty(n_out).uniform_(0.0, 2.0))
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else None

    def clamp_(self) -> None:
        self.syn.clamp_()
        if self.adaptive:
            c = self.cfg
            with torch.no_grad():
                self.tau_u.clamp_(*c.tau_u)
                self.tau_w.clamp_(*c.tau_w)
                self.a.clamp_(*c.a_range)
                self.b.clamp_(*c.b_range)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, C_in, T) spikes -> (B, C_out, T) spikes, spike count."""
        cur = self.syn(x)
        bsz, n, t_len = cur.shape
        if self.bn is not None:
            if self.bn_groups:
                cur = self.bn(cur.reshape(bsz, self.bn_groups, -1)).reshape(bsz, n, t_len)
            else:
                cur = self.bn(cur)
        alpha_s = self.cfg.surrogate_alpha
        u = torch.zeros(bsz, n, device=cur.device, dtype=cur.dtype)
        s = torch.zeros_like(u)
        out = []
        if self.adaptive:
            al = torch.exp(-1.0 / self.tau_u)
            be = torch.exp(-1.0 / self.tau_w)
            w = torch.zeros_like(u)
            for t in range(t_len):
                i_t = cur[:, :, t]
                if self.rec is not None:
                    i_t = i_t + self.rec(s)
                u = al * u + (1.0 - al) * (i_t - w)
                s = spike_st(u - 1.0, alpha_s)
                u = u * (1.0 - s.detach())
                w = be * w + (1.0 - be) * (self.a * u + self.b * s)
                out.append(s)
        else:
            al = math.exp(-1.0 / self.cfg.lif_tau)
            for t in range(t_len):
                i_t = cur[:, :, t]
                if self.rec is not None:
                    i_t = i_t + self.rec(s)
                u = al * u + (1.0 - al) * i_t
                s = spike_st(u - 1.0, alpha_s)
                u = u * (1.0 - s.detach())
                out.append(s)
        spk = torch.stack(out, dim=2)
        count = spk.detach().sum()
        if self.drop is not None:
            spk = self.drop(spk)
        return spk, count


class DASNN(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        rec = list(cfg.recurrent) + [False] * (len(cfg.hidden) - len(cfg.recurrent))
        layers = []
        n_prev = cfg.n_in
        for i, (h, r) in enumerate(zip(cfg.hidden, rec)):
            if i == 0 and cfg.place_filters > 0:
                syn = PlaceDelay(cfg.n_in, cfg.place_filters, cfg.place_kernel, cfg.place_stride, cfg.max_delay,
                                 cfg.weight_gain)
                assert h == syn.n_units, f"hidden[0] must equal place_filters * P = {syn.n_units}"
                layers.append(SpikingLayer(n_prev, h, cfg, r, syn=syn))
            else:
                layers.append(SpikingLayer(n_prev, h, cfg, r))
            n_prev = h
        self.layers = nn.ModuleList(layers)
        self.readout = DelayLinear(n_prev, N_CLASSES, cfg.max_delay if cfg.readout_delay else 1, cfg.weight_gain)
        self.alpha_out = math.exp(-1.0 / cfg.tau_out)
        self.last_rate = 0.0

    def delay_modules(self) -> List[DelayLinear]:
        return [l.syn for l in self.layers] + [self.readout]

    def set_sigma(self, sigma: float) -> None:
        for m in self.delay_modules():
            m.sigma = float(sigma)

    def set_hard(self, hard: bool) -> None:
        for m in self.delay_modules():
            if m.pos is not None:
                m.hard = bool(hard)

    def clamp_(self) -> None:
        for l in self.layers:
            l.clamp_()
        self.readout.clamp_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) counts or spikes -> (B, 20) summed per-step softmax."""
        h = x.transpose(1, 2).contiguous()
        total = torch.zeros((), device=x.device)
        units = 0.0
        for l in self.layers:
            h, c = l(h)
            total = total + c
            units += float(h.shape[0] * h.shape[1] * h.shape[2])
        self.last_hidden_rate = h.mean(2)  # (B, H) time-averaged spikes of the last hidden layer
        cur = self.readout(h)  # (B, 20, T)
        u = torch.zeros(cur.shape[0], cur.shape[1], device=cur.device, dtype=cur.dtype)
        acc = torch.zeros_like(u)
        a = self.alpha_out
        for t in range(cur.shape[2]):
            u = a * u + (1.0 - a) * cur[:, :, t]
            if t >= self.cfg.sum_start:
                acc = acc + F.softmax(u, dim=1)
        self.last_rate = total / max(units, 1.0)
        return acc


def param_groups(model: DASNN, lr: float, lr_pos: float, lr_neuron: float, wd: float) -> List[Dict[str, object]]:
    pos, neuron, decay, no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if name.endswith(".pos"):
            pos.append(p)
        elif name.split(".")[-1] in ("tau_u", "tau_w", "a", "b"):
            neuron.append(p)
        elif p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [{"params": decay, "lr": lr, "weight_decay": wd, "name": "w"},
              {"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": "bn"}]
    if pos:
        groups.append({"params": pos, "lr": lr_pos, "weight_decay": 0.0, "name": "pos"})
    if neuron:
        groups.append({"params": neuron, "lr": lr_neuron, "weight_decay": 0.0, "name": "neuron"})
    return groups


def count_params(model: nn.Module) -> Dict[str, int]:
    tot = sum(p.numel() for p in model.parameters())
    pos = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".pos"))
    return {"total": int(tot), "delays": int(pos), "weights_and_other": int(tot - pos)}


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class SpeakerHead(nn.Module):
    """Speaker classifier behind a gradient-reversal layer (domain-adversarial training).

    Pushes the last hidden layer's rate code to carry no training-speaker identity,
    which targets the unseen-speaker shift of the SHD test file.
    """

    def __init__(self, n_in: int, n_speakers: int, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, n_speakers))

    def forward(self, h: torch.Tensor, lam: float) -> torch.Tensor:
        return self.net(_GradReverse.apply(h, lam))
