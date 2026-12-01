"""Choose random-weight scales that give a target hidden-layer activity.

Energy of an event-driven SNN datapath depends on how many hidden spikes the
network emits. Without trained weights we pick the input/recurrent weight
scale so the mean hidden spike rate (spikes per neuron per 10 ms step) on
SHD TRAIN samples (never the test set) hits a target, by bisection.
"""
import argparse
import json

import numpy as np

import esfa_ref as R


def rate(cfg, data, seed, s_in, rec_ratio, s_out):
    w1, wr, w2 = R.random_weights(cfg, seed, s_in, s_in * rec_ratio, s_out)
    tot = 0
    for (t, u, _, _) in data:
        _, _, st = R.run_sample(cfg, w1, wr, w2, R.encode(cfg, t, u))
        tot += st["hid_spikes"]
    return tot / (len(data) * cfg.n_hid * cfg.t_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shd-train", required=True)
    ap.add_argument("--targets", default="0.02,0.05,0.10")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rec-ratio", type=float, default=0.5)
    ap.add_argument("--scale-out", type=float, default=16.0)
    a = ap.parse_args()
    cfg = R.Cfg()
    import h5py
    with h5py.File(a.shd_train, "r") as f:
        n_all = len(f["labels"])
    idx = sorted(np.random.default_rng(1234).choice(n_all, a.n, replace=False).tolist())
    data = R.load_shd(a.shd_train, idx)
    out = []
    for tgt in [float(x) for x in a.targets.split(",")]:
        lo, hi = 0.5, 64.0
        for _ in range(14):
            mid = (lo * hi) ** 0.5
            r = rate(cfg, data, a.seed, mid, a.rec_ratio, a.scale_out)
            if r < tgt:
                lo = mid
            else:
                hi = mid
        s = round((lo * hi) ** 0.5, 3)
        r = rate(cfg, data, a.seed, s, a.rec_ratio, a.scale_out)
        out.append({"target_rate": tgt, "scale_in": s, "scale_rec": round(s * a.rec_ratio, 3),
                    "scale_out": a.scale_out, "train_rate": r})
        print(json.dumps(out[-1]), flush=True)
    print(json.dumps({"calibration": out, "train_indices": idx, "weight_seed": a.seed}))


if __name__ == "__main__":
    main()
