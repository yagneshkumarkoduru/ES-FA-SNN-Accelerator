"""Integer-exact inference path for ShdNet (numpy int64, no torch).

This is the reference a later RTL implementation should match bit for bit.
Per time step and per hidden neuron it performs exactly one processing-element
update in the arithmetic of hardware/compute/lif_neuron_pe.v, extended with
the optional per-neuron shift and adaptation fields:

    i   = wrap16(ff[t] + sum_j Wrec[h, j] * z[t-1, j])
    v'  = wrap16(v - (v >>> kv[h]) + i - w)          # stock PE: kv = 3, w = 0
    z   = v' >= 64
    v   = 0 if z else v'                              # PE RESET_VALUE = 0
    w   = wrap16(w - (w >>> kw[h]) + ((a[h] * v) >>> 8) + b[h] * z)

where ff[t] = sum_c W[h, c] * x[t - d[h, c], c] (integer delay line) and
wrap16 is two's-complement 16-bit wrap-around. The readout is a set of 20
non-spiking accumulators o = o - (o >>> ko) + Wout z (64-bit, no wrap); the
prediction is argmax over classes of sum_{t >= sum_start} o[t].

Sums of spike-times-integer-weight products are computed with float64 BLAS,
which is exact for integers below 2^53, then cast to int64.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

FORMAT = "esfa-shd-int-v1"


def wrap16(x: np.ndarray) -> np.ndarray:
    return ((x + 32768) & 0xFFFF) - 32768


def wrap_bits(x: np.ndarray, bits: int) -> np.ndarray:
    half = 1 << (bits - 1)
    return ((x + half) & ((1 << bits) - 1)) - half


def export_model(model, meta: Dict[str, object]) -> Dict[str, object]:
    """Extract integer parameters from a ShdNet (any mode) into a plain dict."""
    import torch

    cfg = model.cfg
    layers: List[Dict[str, object]] = []
    with torch.no_grad():
        for l in model.layers:
            c = l.coeffs(True)
            entry: Dict[str, object] = {
                "w_ff": l.ff.weight.integer().cpu().tolist(),
                "delay": l.ff.delays_int().cpu().tolist() if l.ff.use_delays else None,
                "w_rec": l.rec.integer().cpu().tolist() if l.rec is not None else None,
                "kv": c["kv"].round().long().cpu().tolist(),
            }
            if cfg.neuron == "adapt":
                entry["kw"] = c["kw"].round().long().cpu().tolist()
                entry["a"] = c["a"].round().long().cpu().tolist()
                entry["b"] = c["b"].round().long().cpu().tolist()
            layers.append(entry)
        ko = model.ko().round().long().cpu().tolist()
        out = {
            "format": FORMAT,
            "thr": 64,
            "reset": cfg.reset,
            "a_shift": 8,
            "neuron": cfg.neuron,
            "w_bits": cfg.w_bits,
            "sum_start": cfg.sum_start,
            "state_bits": cfg.state_bits,
            "layers": layers,
            "readout": {"w": model.out_w.integer().cpu().tolist(), "ko": ko},
            "meta": meta,
        }
    return out


def save_export(d: Dict[str, object], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")


def _ff_current(x: np.ndarray, w: np.ndarray, delay: Optional[np.ndarray]) -> np.ndarray:
    """x: (B, T, C) int; w: (H, C) int; delay: (H, C) int or None -> (B, T, H) int64."""
    xf = x.astype(np.float64)
    if delay is None:
        return np.rint(xf @ w.T.astype(np.float64)).astype(np.int64)
    b, t, _ = x.shape
    out = np.zeros((b, t, w.shape[0]), dtype=np.float64)
    for d in np.unique(delay):
        wd = np.where(delay == d, w, 0).astype(np.float64)
        if d == 0:
            out += xf @ wd.T
        elif d < t:
            out[:, d:, :] += xf[:, : t - d, :] @ wd.T
    return np.rint(out).astype(np.int64)


def run(d: Dict[str, object], x: np.ndarray, return_spikes: bool = False):
    """x: (B, T, C) non-negative integer counts. Returns scores (B, 20) int64
    and, optionally, the list of per-layer spike rasters (B, T, H) uint8."""
    h = x.astype(np.int64)
    rasters = []
    stats = {"overflow_events": 0}
    sb = int(d.get("state_bits", 16))  # type: ignore[arg-type]
    lim = 1 << (sb - 1)
    for L in d["layers"]:  # type: ignore[index]
        w = np.asarray(L["w_ff"], dtype=np.int64)
        delay = np.asarray(L["delay"], dtype=np.int64) if L["delay"] is not None else None
        ff = _ff_current(h, w, delay)
        stats["overflow_events"] += int(np.count_nonzero((ff < -lim) | (ff > lim - 1)))
        ff = wrap_bits(ff, sb)
        wrec = np.asarray(L["w_rec"], dtype=np.float64).T if L["w_rec"] is not None else None
        kv = np.asarray(L["kv"], dtype=np.int64)[None, :]
        adapt = d["neuron"] == "adapt"
        if adapt:
            kw = np.asarray(L["kw"], dtype=np.int64)[None, :]
            a = np.asarray(L["a"], dtype=np.int64)[None, :]
            bb = np.asarray(L["b"], dtype=np.int64)[None, :]
        bsz, t_len, n = ff.shape
        v = np.zeros((bsz, n), dtype=np.int64)
        wa = np.zeros((bsz, n), dtype=np.int64)
        z = np.zeros((bsz, n), dtype=np.int64)
        out = np.zeros((bsz, t_len, n), dtype=np.uint8)
        for t in range(t_len):
            i_t = ff[:, t]
            if wrec is not None:
                i_t = wrap_bits(i_t + np.rint(z.astype(np.float64) @ wrec).astype(np.int64), sb)
            raw = v - (v >> kv) + i_t - (wa if adapt else 0)
            stats["overflow_events"] += int(np.count_nonzero((raw < -lim) | (raw > lim - 1)))
            v_new = wrap_bits(raw, sb)
            z = (v_new >= d["thr"]).astype(np.int64)
            if d["reset"] == "hard":
                v = np.where(z == 1, 0, v_new)
            else:
                v = v_new - d["thr"] * z
            if adapt:
                wa = wrap_bits(wa - (wa >> kw) + ((a * v) >> d["a_shift"]) + bb * z, sb)
            out[:, t] = z
        rasters.append(out)
        h = out.astype(np.int64)
    wo = np.asarray(d["readout"]["w"], dtype=np.float64)  # type: ignore[index]
    ko = np.asarray(d["readout"]["ko"], dtype=np.int64)[None, :]  # type: ignore[index]
    ro = np.rint(h.astype(np.float64) @ wo.T).astype(np.int64)
    o = np.zeros((h.shape[0], wo.shape[0]), dtype=np.int64)
    score = np.zeros_like(o)
    for t in range(ro.shape[1]):
        o = o - (o >> ko) + ro[:, t]
        if t >= d["sum_start"]:
            score += o
    if return_spikes:
        return score, rasters, stats
    return score, stats


def accuracy(d: Dict[str, object], x: np.ndarray, y: np.ndarray, batch: int = 256) -> Dict[str, object]:
    correct = 0
    spikes = 0
    overflow = 0
    for i in range(0, len(y), batch):
        score, rasters, st = run(d, x[i:i + batch], return_spikes=True)
        correct += int((score.argmax(1) == y[i:i + batch]).sum())
        spikes += int(sum(r.sum() for r in rasters))
        overflow += st["overflow_events"]
    n_neurons = sum(len(L["kv"]) for L in d["layers"])  # type: ignore[index]
    return {
        "acc": correct / len(y),
        "n": int(len(y)),
        "mean_spikes_per_sample": spikes / len(y),
        "hidden_rate": spikes / (len(y) * x.shape[1] * n_neurons),
        "overflow_events": overflow,
    }


def synaptic_ops(d: Dict[str, object], x: np.ndarray, batch: int = 256) -> Dict[str, float]:
    """Event-driven synaptic operations per sample: every input event or
    spike costs one accumulate per outgoing synapse."""
    total_in = 0.0
    total_hid = 0.0
    n = len(x)
    for i in range(0, n, batch):
        xb = x[i:i + batch]
        _, rasters, _ = run(d, xb, return_spikes=True)
        h0 = len(d["layers"][0]["kv"])  # type: ignore[index]
        total_in += float(xb.sum()) * h0
        for li, r in enumerate(rasters):
            fan = 0
            L = d["layers"][li]  # type: ignore[index]
            if L["w_rec"] is not None:
                fan += len(L["kv"])
            if li + 1 < len(d["layers"]):  # type: ignore[arg-type]
                fan += len(d["layers"][li + 1]["kv"])  # type: ignore[index]
            else:
                fan += len(d["readout"]["w"])  # type: ignore[index]
            total_hid += float(r.sum()) * fan
    return {"input_sops_per_sample": total_in / n, "hidden_sops_per_sample": total_hid / n,
            "total_sops_per_sample": (total_in + total_hid) / n}
