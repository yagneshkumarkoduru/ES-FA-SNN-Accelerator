"""Bit-exact integer reference model of hardware/silicon/rtl/esfa_core.v.

Also generates the stimulus consumed by the RTL / gate-level testbench:
  * weight memory image (one P*W_W-bit hex word per line, layout as in RTL)
  * token stream per sample (op<<CH_W | chan, hex)
  * expected readout accumulators and class per sample

Input encoding of SHD: 700 cochlea channels pooled by 5 into 140 channels,
10 ms bins, T = 100 steps (all SHD spikes are < 1 s), binary per
(step, pooled channel) by default ("count" mode emits one event per spike).

Everything here is integer arithmetic; the RTL must agree exactly.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict

import numpy as np

V_MIN, V_MAX = -(1 << 15), (1 << 15) - 1


@dataclass
class Cfg:
    n_in: int = 140
    n_hid: int = 128
    n_out: int = 20
    p: int = 8
    w_w: int = 8
    v_w: int = 16
    acc_w: int = 24
    leak_shift: int = 3
    theta: int = 64
    recurrent: int = 1
    pool: int = 5
    dt: float = 0.01
    t_steps: int = 100
    input_mode: str = "binary"

    @property
    def hw(self):
        return self.n_hid // self.p

    @property
    def ow(self):
        return (self.n_out + self.p - 1) // self.p

    @property
    def wr_base(self):
        return self.n_in * self.hw

    @property
    def w2_base(self):
        return self.wr_base + (self.n_hid * self.hw if self.recurrent else 0)

    @property
    def wm_depth(self):
        return self.w2_base + self.n_hid * self.ow

    @property
    def ch_w(self):
        return max(1, int(np.ceil(np.log2(self.n_in))))


# ----------------------------------------------------------------------------
# data
def load_shd(path, idx=None):
    import h5py

    f = h5py.File(path, "r")
    times, units = f["spikes"]["times"], f["spikes"]["units"]
    labels = f["labels"][:]
    if idx is None:
        idx = range(len(labels))
    out = [(np.asarray(times[i]), np.asarray(units[i]), int(labels[i]), int(i)) for i in idx]
    f.close()
    return out


def encode(cfg: Cfg, t, u):
    """Return list (length T) of input-channel event lists, in stream order."""
    step = np.minimum((t / cfg.dt).astype(np.int64), cfg.t_steps - 1)
    ch = (u // cfg.pool).astype(np.int64)
    key = step * cfg.n_in + ch
    if cfg.input_mode == "binary":
        key = np.unique(key)
    else:
        key = np.sort(key)
    steps = [[] for _ in range(cfg.t_steps)]
    for k in key.tolist():
        steps[k // cfg.n_in].append(k % cfg.n_in)
    return steps


# ----------------------------------------------------------------------------
# weights
def random_weights(cfg: Cfg, seed: int, scale_in: float, scale_rec: float, scale_out: float):
    """Random signed integer weights of the target size (NOT trained)."""
    rng = np.random.default_rng(seed)
    lim = (1 << (cfg.w_w - 1)) - 1

    def g(shape, s):
        return np.clip(np.rint(rng.normal(0.0, s, shape)), -lim - 1, lim).astype(np.int64)

    w1 = g((cfg.n_in, cfg.n_hid), scale_in)
    wr = g((cfg.n_hid, cfg.n_hid), scale_rec) if cfg.recurrent else np.zeros((cfg.n_hid, cfg.n_hid), np.int64)
    w2 = g((cfg.n_hid, cfg.n_out), scale_out)
    return w1, wr, w2


def pack_wmem(cfg: Cfg, w1, wr, w2):
    """Weight memory image as list of python ints (P*W_W bits each)."""
    mask = (1 << cfg.w_w) - 1

    def pack_row(row, nwords):
        words = []
        padded = np.zeros(nwords * cfg.p, np.int64)
        padded[: len(row)] = row
        for w in range(nwords):
            val = 0
            for b in range(cfg.p):
                val |= (int(padded[w * cfg.p + b]) & mask) << (b * cfg.w_w)
            words.append(val)
        return words

    mem = []
    for c in range(cfg.n_in):
        mem += pack_row(w1[c], cfg.hw)
    if cfg.recurrent:
        for j in range(cfg.n_hid):
            mem += pack_row(wr[j], cfg.hw)
    for j in range(cfg.n_hid):
        mem += pack_row(w2[j], cfg.ow)
    assert len(mem) == cfg.wm_depth
    return mem


# ----------------------------------------------------------------------------
# reference model
def run_sample(cfg: Cfg, w1, wr, w2, steps):
    sh = cfg.leak_shift
    v = np.zeros(cfg.n_hid, np.int64)
    o = np.zeros(cfg.n_out, np.int64)
    acc = np.zeros(cfg.n_out, np.int64)
    prev = np.zeros(0, np.int64)
    st = dict(in_events=0, hid_spikes=0, rec_rows=0, out_rows=0, list_entries=0,
              steps=cfg.t_steps)
    for t in range(cfg.t_steps):
        if cfg.recurrent:
            for j in prev.tolist():
                v = np.clip(v + wr[j], V_MIN, V_MAX)
            st["rec_rows"] += len(prev)
        for c in steps[t]:
            v = np.clip(v + w1[c], V_MIN, V_MAX)
        st["in_events"] += len(steps[t])
        s = v >= cfg.theta
        v = np.where(s, v - cfg.theta, v)
        v = v - (v >> sh)
        spk = np.nonzero(s)[0]
        st["hid_spikes"] += len(spk)
        st["list_entries"] += len(np.unique(spk // cfg.p))
        for j in spk.tolist():
            o = np.clip(o + w2[j], V_MIN, V_MAX)
        st["out_rows"] += len(spk)
        acc = acc + o
        o = o - (o >> sh)
        prev = spk
    assert np.all(np.abs(acc) < (1 << (cfg.acc_w - 1))), "accumulator overflow"
    pred = int(np.argmax(acc))  # first maximum, same as RTL strict '>'
    # recurrent rows of the last step are never executed by the RTL
    # (end-of-sample token skips them); they are not counted above either
    # because prev of step T-1 is consumed by no further step.
    hw, ow = cfg.hw, cfg.ow
    st["sop_in"] = st["in_events"] * cfg.n_hid
    st["sop_rec"] = st["rec_rows"] * cfg.n_hid
    st["sop_out"] = st["out_rows"] * cfg.n_out
    st["sop_total"] = st["sop_in"] + st["sop_rec"] + st["sop_out"]
    st["wmem_reads"] = (st["in_events"] + st["rec_rows"]) * hw + st["out_rows"] * ow
    return acc, pred, st


def tokens_for(cfg: Cfg, steps):
    toks = []
    for t in range(cfg.t_steps):
        for c in steps[t]:
            toks.append((0 << cfg.ch_w) | c)
        toks.append((1 << cfg.ch_w))
    toks.append((2 << cfg.ch_w))
    return toks


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shd", default=os.environ.get("SHD_TEST_H5", ""), help="path to shd_test.h5")
    ap.add_argument("--out", required=True, help="output directory for stimulus files")
    ap.add_argument("--n-samples", type=int, default=0, help="0 = all test samples")
    ap.add_argument("--sample-seed", type=int, default=0, help="seed for choosing the sample subset")
    ap.add_argument("--weights", default="", help="optional .npz with int W1 (n_in,n_hid), Wr, W2, theta")
    ap.add_argument("--weight-seed", type=int, default=1)
    ap.add_argument("--scale-in", type=float, default=12.0)
    ap.add_argument("--scale-rec", type=float, default=6.0)
    ap.add_argument("--scale-out", type=float, default=16.0)
    ap.add_argument("--theta", type=int, default=64)
    ap.add_argument("--input-mode", default="binary", choices=["binary", "count"])
    a = ap.parse_args()

    cfg = Cfg(theta=a.theta, input_mode=a.input_mode)
    os.makedirs(a.out, exist_ok=True)
    if a.weights:
        z = np.load(a.weights)
        w1, wr, w2 = (z["W1"].astype(np.int64), z["Wr"].astype(np.int64), z["W2"].astype(np.int64))
        if "theta" in z:
            cfg.theta = int(z["theta"])
        wsrc = {"kind": "trained", "file": os.path.basename(a.weights)}
    else:
        w1, wr, w2 = random_weights(cfg, a.weight_seed, a.scale_in, a.scale_rec, a.scale_out)
        wsrc = {"kind": "random_untrained", "seed": a.weight_seed, "scale_in": a.scale_in,
                "scale_rec": a.scale_rec, "scale_out": a.scale_out}

    mem = pack_wmem(cfg, w1, wr, w2)
    hexw = (cfg.p * cfg.w_w + 3) // 4
    with open(os.path.join(a.out, "wmem.hex"), "w") as f:
        for m in mem:
            f.write(f"{m:0{hexw}x}\n")

    import h5py
    with h5py.File(a.shd, "r") as f:
        n_all = len(f["labels"])
    if a.n_samples and a.n_samples < n_all:
        rng = np.random.default_rng(a.sample_seed)
        idx = sorted(rng.choice(n_all, a.n_samples, replace=False).tolist())
    else:
        idx = list(range(n_all))
    data = load_shd(a.shd, idx)

    tok_lines, exp_lines, stats = [], [], []
    for (t, u, lab, i) in data:
        steps = encode(cfg, t, u)
        acc, pred, st = run_sample(cfg, w1, wr, w2, steps)
        toks = tokens_for(cfg, steps)
        tok_lines.append(toks)
        exp_lines.append(f"{i} {pred} " + " ".join(str(int(x)) for x in acc))
        st.update(index=i, label=lab, pred=pred, n_tokens=len(toks))
        stats.append(st)

    hext = (cfg.ch_w + 2 + 3) // 4
    with open(os.path.join(a.out, "tokens.hex"), "w") as f:
        for toks in tok_lines:
            for k in toks:
                f.write(f"{k:0{hext}x}\n")
    with open(os.path.join(a.out, "expected.txt"), "w") as f:
        f.write("\n".join(exp_lines) + "\n")
    meta = {"cfg": asdict(cfg), "weights": wsrc, "samples": idx, "n_samples": len(idx),
            "total_tokens": int(sum(len(x) for x in tok_lines)),
            "wm_depth": cfg.wm_depth, "stats": stats}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f)
    acc_rate = float(np.mean([s["pred"] == s["label"] for s in stats]))
    hs = np.array([s["hid_spikes"] for s in stats]) / (cfg.n_hid * cfg.t_steps)
    print(json.dumps({"n": len(idx), "tokens": meta["total_tokens"],
                      "mean_in_events": float(np.mean([s["in_events"] for s in stats])),
                      "mean_hid_rate_per_step": float(hs.mean()),
                      "mean_sop": float(np.mean([s["sop_total"] for s in stats])),
                      "accuracy_vs_label": acc_rate}))


if __name__ == "__main__":
    main()
