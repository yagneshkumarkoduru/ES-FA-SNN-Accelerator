"""Stimulus and expected results for running a TRAINED integer SHD model on the
ES-FA core (ADAPT = 1 build of rtl/esfa_core.v).

The trained model is an export of experiments/shd_clean (format esfa-shd-int-v1,
one recurrent ShiftAdapt layer, no delays). Its reference semantics are those of
experiments/shd_clean/intsim.py:

    i   = wrap16(sum_c W[h,c] x[t,c] + sum_j Wrec[h,j] z[t-1,j])
    v'  = wrap16(v - (v >>> kv) + i - w)
    z   = v' >= 64 ;  v = 0 if z else v'
    w   = wrap16(w - (w >>> kw) + ((a v) >>> 8) + b z)
    o   = o - (o >>> ko) + Wout z         (per class ko, no wrap)
    score = sum_t o ;  class = first argmax

The core accumulates the synaptic input of step t directly onto a stored base
value vb = wrap16(v - (v >>> kv) - w), which is the same sum modulo 2^16, so the
two are bit-identical whenever intsim's own result is.

Input: the SHD test file binned exactly as experiments/shd_clean/data.py does
(10 ms bins, events at t >= 1 s dropped, 700 channels pooled by 5, counts);
a count of k in (t, c) becomes k input events.

Outputs (in --out): wmem.hex (P*8-bit words: W1, Wrec, Wout rows as in
esfa_ref.pack_wmem), params.hex (one word per hidden word: per lane kv[3] kw[4]
a[8] b[8]), ko.hex, tokens.hex, expected.txt (sample class score0..19),
meta.json (with per-sample stats). Also prints intsim accuracy on the samples.

usage: python trained_ref.py --export seed_1_int.json --shd shd_test.h5 --out DIR [--n 0] [--lanes 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "shd_clean"))
import esfa_ref  # noqa: E402
import intsim  # noqa: E402  (numpy-only functions)

P, W_W, N_IN, N_HID, N_OUT, T = 8, 8, 140, 128, 20, 100


def bin_shd(path, n=0, dt_ms=10.0, t_max_ms=1000.0, pool=5):
    import h5py
    n_t = int(round(t_max_ms / dt_ms))
    with h5py.File(path, "r") as f:
        times = f["spikes"]["times"][:]
        units = f["spikes"]["units"][:]
        labels = np.asarray(f["labels"][:], dtype=np.int64)
    cnt = len(labels) if n <= 0 else min(n, len(labels))
    out = np.zeros((cnt, n_t, 700 // pool), dtype=np.uint16)
    for i in range(cnt):
        ts = np.asarray(times[i], dtype=np.float64)
        us = np.asarray(units[i], dtype=np.int64)
        b = np.floor(ts * 1000.0 / dt_ms).astype(np.int64)
        m = (b >= 0) & (b < n_t) & (us >= 0) & (us < 700)
        np.add.at(out[i], (b[m], us[m] // pool), 1)
    return np.minimum(out, 255).astype(np.uint8), labels[:cnt]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--shd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=8, choices=[4, 8])
    ap.add_argument("--binary", action="store_true", help="model trained with --binary-input")
    a = ap.parse_args()
    global P
    P = a.lanes
    d = json.load(open(a.export))
    L = d["layers"][0]
    assert d["neuron"] == "adapt" and d["reset"] == "hard" and d["thr"] == 64 and d["a_shift"] == 8
    assert len(d["layers"]) == 1 and L["delay"] is None and int(d.get("state_bits", 16)) == 16
    assert int(d.get("sum_start", 0)) == 0
    w1 = np.asarray(L["w_ff"], np.int64).T          # (C, H)
    wr = np.asarray(L["w_rec"], np.int64).T         # (H_from, H_to)
    w2 = np.asarray(d["readout"]["w"], np.int64).T  # (H, O)
    kv, kw = np.asarray(L["kv"]), np.asarray(L["kw"])
    aa, bb = np.asarray(L["a"]), np.asarray(L["b"])
    ko = np.asarray(d["readout"]["ko"])
    assert kv.min() >= 0 and kv.max() <= 7 and kw.min() >= 0 and kw.max() <= 15
    assert -128 <= aa.min() and aa.max() <= 127 and -128 <= bb.min() and bb.max() <= 127
    assert ko.min() >= 0 and ko.max() <= 7
    cfg = esfa_ref.Cfg(n_in=N_IN, n_hid=N_HID, n_out=N_OUT, p=P, w_w=W_W, recurrent=1)
    os.makedirs(a.out, exist_ok=True)
    mem = esfa_ref.pack_wmem(cfg, w1, wr, w2)
    with open(os.path.join(a.out, "wmem.hex"), "w") as f:
        for v in mem:
            f.write(f"{v:0{P * W_W // 4}x}\n")
    # per-lane parameter word: [b(8) a(8) kw(4) kv(3)] = 23 bits per lane
    with open(os.path.join(a.out, "params.hex"), "w") as f:
        for wd in range(N_HID // P):
            val = 0
            for ln in range(P):
                h = wd * P + ln
                lane = (int(kv[h]) & 7) | ((int(kw[h]) & 15) << 3) | ((int(aa[h]) & 255) << 7) | ((int(bb[h]) & 255) << 15)
                val |= lane << (23 * ln)
            f.write(f"{val:0{(23 * P + 3) // 4}x}\n")
    with open(os.path.join(a.out, "ko.hex"), "w") as f:
        for k in ko.tolist():
            f.write(f"{k:x}\n")
    x, y = bin_shd(a.shd, a.n)
    if a.binary:
        x = np.minimum(x, 1)
    score, rasters, st = intsim.run(d, x, return_spikes=True)
    pred = score.argmax(1)
    acc = float((pred == y).mean())
    # widths needed by the readout (no wrap allowed there)
    ro = rasters[0].astype(np.int64) @ w2
    o = np.zeros((len(x), N_OUT), np.int64)
    omax = 0
    for t in range(T):
        o = o - (o >> ko[None, :]) + ro[:, t]
        omax = max(omax, int(np.abs(o).max()))
    smax = int(np.abs(score).max())
    toks, stats = [], []
    ch_w = cfg.ch_w
    for i in range(len(x)):
        n_ev = 0
        for t in range(T):
            cs = np.nonzero(x[i, t])[0]
            for c in cs.tolist():
                for _ in range(int(x[i, t, c])):
                    toks.append(c)
                    n_ev += 1
            toks.append(1 << ch_w)
        toks.append(2 << ch_w)
        hs = int(rasters[0][i].sum())
        words = int(sum(len(np.unique(np.nonzero(rasters[0][i, t])[0] // P)) for t in range(T)))
        rec_rows = int(rasters[0][i, :T - 1].sum())
        stats.append({"index": i, "label": int(y[i]), "pred": int(pred[i]), "in_events": n_ev, "hid_spikes": hs,
                      "list_entries": words, "sop_total": n_ev * N_HID + rec_rows * N_HID + hs * N_OUT,
                      "wmem_reads": (n_ev + rec_rows) * (N_HID // P) + hs * ((N_OUT + P - 1) // P)})
    with open(os.path.join(a.out, "tokens.hex"), "w") as f:
        for tk in toks:
            f.write(f"{tk:x}\n")
    with open(os.path.join(a.out, "expected.txt"), "w") as f:
        for i in range(len(x)):
            f.write(f"{i} {int(pred[i])} " + " ".join(str(int(s)) for s in score[i]) + "\n")
    meta = {"cfg": {"n_in": N_IN, "n_hid": N_HID, "n_out": N_OUT, "p": P, "w_w": W_W, "v_w": 16,
                    "model": "trained ShiftAdapt export", "export": os.path.basename(a.export)},
            "n_samples": len(x), "total_tokens": len(toks), "stats": stats,
            "intsim_acc": acc, "readout_abs_max": omax, "score_abs_max": smax,
            "overflow_events_state16": int(st["overflow_events"])}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    print(json.dumps({"n": len(x), "intsim_acc": round(acc, 4), "tokens": len(toks), "readout_abs_max": omax,
                      "score_abs_max": smax, "mean_in_events": float(np.mean([s["in_events"] for s in stats])),
                      "hidden_rate": float(np.mean([s["hid_spikes"] for s in stats]) / (N_HID * T)),
                      "mean_sop": float(np.mean([s["sop_total"] for s in stats])),
                      "mean_wmem_reads": float(np.mean([s["wmem_reads"] for s in stats]))}))


if __name__ == "__main__":
    main()
