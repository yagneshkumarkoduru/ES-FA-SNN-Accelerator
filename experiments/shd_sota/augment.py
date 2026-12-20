"""Spike-domain augmentation on binned SHD rasters (GPU, per batch).

All functions take x as (B, T, C) float counts and a torch.Generator so the
augmentation stream is reproducible per seed.

Speaker-variation model (the SHD test file is 81% unseen speakers):
* channel shift      : formant / pitch offset along the cochlear axis
                       (EventProp loss-shaping paper uses +-40 of 700 raw).
* channel warp       : vocal-tract-length style stretch of the channel axis
                       around a random anchor (VTLP analogue, in-house here).
* time stretch/shift : speaking rate and onset jitter.
* blend              : same-class mixing with centre-of-mass alignment
                       (EventProp loss shaping; DelRec).
* mixup              : cross-class mixing with soft targets.
* drop               : random bin dropout and channel / time masks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch


@dataclass
class AugConfig:
    ch_shift: int = 0          # max |shift| in (pooled) channels
    ch_warp: float = 0.0       # factor in [1 - w, 1 + w]
    t_stretch: float = 0.0     # factor in [1 - s, 1 + s]
    t_shift: int = 0           # max |shift| in steps
    blend_p: float = 0.0       # probability a sample is replaced by a same-class blend
    mixup_p: float = 0.0       # probability a batch is mixed up across classes
    mixup_alpha: float = 0.5
    drop_bin: float = 0.0      # per-bin dropout probability
    ch_mask: int = 0           # width of one random channel mask (0 = off)
    t_mask: int = 0            # width of one random time mask (0 = off)
    drop_ch: float = 0.0       # probability a channel is silenced for the whole sample
    p_apply: float = 1.0       # probability a sample receives the geometric augmentations

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def any(self) -> bool:
        return any(v not in (0, 0.0) for k, v in asdict(self).items() if k not in ("p_apply", "mixup_alpha"))


def _rand(b: int, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    return torch.rand(b, device=dev, generator=gen)


def resample_time(x: torch.Tensor, factor: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Nearest resampling along T: out[t] = x[(t - shift) / factor] (zero outside)."""
    b, t, c = x.shape
    grid = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(0)
    src = ((grid - shift.unsqueeze(1)) / factor.unsqueeze(1)).round().long()
    valid = ((src >= 0) & (src < t)).to(x.dtype).unsqueeze(-1)
    src = src.clamp(0, t - 1)
    return torch.gather(x, 1, src.unsqueeze(-1).expand(b, t, c)) * valid


def resample_channels(x: torch.Tensor, factor: torch.Tensor, anchor: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Nearest resampling along C: out[c] = x[anchor + (c - shift - anchor) / factor]."""
    b, t, c = x.shape
    grid = torch.arange(c, device=x.device, dtype=torch.float32).unsqueeze(0)
    src = (anchor.unsqueeze(1) + (grid - shift.unsqueeze(1) - anchor.unsqueeze(1)) / factor.unsqueeze(1)).round().long()
    valid = ((src >= 0) & (src < c)).to(x.dtype).unsqueeze(1)
    src = src.clamp(0, c - 1)
    return torch.gather(x, 2, src.unsqueeze(1).expand(b, t, c)) * valid


def centre_of_mass_t(x: torch.Tensor) -> torch.Tensor:
    w = x.sum(2)  # (B, T)
    t = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
    return (w * t).sum(1) / w.sum(1).clamp_min(1.0)


def blend(x: torch.Tensor, partner: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Same-class blend: align partner's time centre of mass to x, keep each bin from either with p=0.5."""
    b = x.shape[0]
    shift = (centre_of_mass_t(x) - centre_of_mass_t(partner)).round()
    ones = torch.ones(b, device=x.device)
    p2 = resample_time(partner, ones, shift)
    m = torch.rand(x.shape, device=x.device, generator=gen) < 0.5
    return torch.where(m, x, p2)


def apply(x: torch.Tensor, cfg: AugConfig, gen: torch.Generator,
          partner: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Augment a batch. `partner` (same shape, same labels) enables blend."""
    b, t, c = x.shape
    dev = x.device
    if cfg.blend_p > 0 and partner is not None:
        sel = (_rand(b, gen, dev) < cfg.blend_p).view(b, 1, 1)
        x = torch.where(sel, blend(x, partner, gen), x)
    on = (_rand(b, gen, dev) < cfg.p_apply).float()
    if cfg.t_stretch > 0 or cfg.t_shift > 0:
        f = 1.0 + (_rand(b, gen, dev) * 2 - 1) * cfg.t_stretch * on
        s = torch.zeros(b, device=dev)
        if cfg.t_shift > 0:
            s = torch.randint(-cfg.t_shift, cfg.t_shift + 1, (b,), device=dev, generator=gen).float() * on
        x = resample_time(x, f, s)
    if cfg.ch_shift > 0 or cfg.ch_warp > 0:
        f = 1.0 + (_rand(b, gen, dev) * 2 - 1) * cfg.ch_warp * on
        anchor = _rand(b, gen, dev) * (c - 1)
        s = torch.zeros(b, device=dev)
        if cfg.ch_shift > 0:
            s = torch.randint(-cfg.ch_shift, cfg.ch_shift + 1, (b,), device=dev, generator=gen).float() * on
        x = resample_channels(x, f, anchor, s)
    if cfg.drop_bin > 0:
        x = x * (torch.rand(x.shape, device=dev, generator=gen) >= cfg.drop_bin).to(x.dtype)
    if cfg.drop_ch > 0:
        x = x * (torch.rand(b, 1, c, device=dev, generator=gen) >= cfg.drop_ch).to(x.dtype)
    if cfg.ch_mask > 0:
        w = torch.randint(0, cfg.ch_mask + 1, (b, 1), device=dev, generator=gen)
        st = (_rand(b, gen, dev).unsqueeze(1) * (c - w)).long()
        idx = torch.arange(c, device=dev).unsqueeze(0)
        keep = ~((idx >= st) & (idx < st + w))
        x = x * keep.unsqueeze(1).to(x.dtype)
    if cfg.t_mask > 0:
        w = torch.randint(0, cfg.t_mask + 1, (b, 1), device=dev, generator=gen)
        st = (_rand(b, gen, dev).unsqueeze(1) * (t - w)).long()
        idx = torch.arange(t, device=dev).unsqueeze(0)
        keep = ~((idx >= st) & (idx < st + w))
        x = x * keep.unsqueeze(2).to(x.dtype)
    return x


def mixup(x: torch.Tensor, y: torch.Tensor, cfg: AugConfig, gen: torch.Generator
          ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Cross-class mixup on rasters by bin selection: a fraction lam of bins from x, rest from a permuted x."""
    b = x.shape[0]
    lam = float(torch.distributions.Beta(cfg.mixup_alpha, cfg.mixup_alpha).sample())
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(b, device=x.device, generator=gen)
    m = torch.rand(x.shape, device=x.device, generator=gen) < lam
    return torch.where(m, x, x[perm]), y, y[perm], lam


def tta_views(x: torch.Tensor, policy: str) -> list:
    """Deterministic test-time views. policy: none | warp3 | warp5 | shift3."""
    b = x.shape[0]
    dev = x.device
    ones = torch.ones(b, device=dev)
    zeros = torch.zeros(b, device=dev)
    anchor = torch.full((b,), (x.shape[2] - 1) / 2.0, device=dev)
    if policy == "none":
        return [x]
    if policy == "warp3":
        return [x] + [resample_time(x, ones * f, zeros) for f in (0.92, 1.08)]
    if policy == "warp5":
        return [x] + [resample_time(x, ones * f, zeros) for f in (0.9, 0.95, 1.05, 1.1)]
    if policy == "shift3":
        return [x] + [resample_channels(x, ones, anchor, zeros + s) for s in (-1.0, 1.0)]
    if policy == "warpshift5":
        return ([x] + [resample_time(x, ones * f, zeros) for f in (0.92, 1.08)]
                + [resample_channels(x, ones, anchor, zeros + s) for s in (-1.0, 1.0)])
    raise ValueError(policy)
