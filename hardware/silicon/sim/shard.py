"""Split a token stream into per-core shards and check RTL output against the
Python reference (bit-exact: class and all readout accumulators)."""
import json
import os
import sys

import numpy as np

PHASES = ["IDLE", "INROW", "REC", "FIRE", "FDRAIN", "OSYN", "OLEAK", "ARGMAX", "RESULT", "CLEAR", "ARGWAIT"]


def split(stim, n):
    meta = json.load(open(os.path.join(stim, "meta.json")))
    ch_w = max(1, int(np.ceil(np.log2(meta["cfg"]["n_in"]))))
    lines = open(os.path.join(stim, "tokens.hex")).read().split()
    samples, cur = [], []
    for ln in lines:
        cur.append(ln)
        if (int(ln, 16) >> ch_w) == 2:
            samples.append(cur)
            cur = []
    assert not cur and len(samples) == meta["n_samples"]
    bounds = np.linspace(0, len(samples), n + 1).astype(int)
    shards = []
    for s in range(n):
        lo, hi = int(bounds[s]), int(bounds[s + 1])
        with open(os.path.join(stim, f"tokens_{s}.hex"), "w") as f:
            for smp in samples[lo:hi]:
                f.write("\n".join(smp) + "\n")
        shards.append([lo, hi])
    json.dump(shards, open(os.path.join(stim, "shards.json"), "w"))


def parse(path):
    res, ph = {}, {}
    for ln in open(path):
        p = ln.split()
        if not p:
            continue
        if p[0] == "R":
            res[int(p[1])] = (int(p[2]), int(p[3]), int(p[4]), [int(x) for x in p[5:]])
        elif p[0] == "P":
            ph[int(p[1])] = [int(x) for x in p[2:]]
    return res, ph


def check(stim, rundir, n, tag="rtl"):
    meta = json.load(open(os.path.join(stim, "meta.json")))
    shards = json.load(open(os.path.join(stim, "shards.json")))
    exp = [ln.split() for ln in open(os.path.join(stim, "expected.txt")) if ln.strip()]
    mism, rows = [], []
    for s in range(n):
        lo, hi = shards[s]
        res, ph = parse(os.path.join(rundir, f"{tag}_{s}.txt"))
        for k in range(hi - lo):
            g = lo + k
            e = exp[g]
            st = meta["stats"][g]
            if k not in res:
                mism.append({"sample": g, "why": "missing"})
                continue
            cls, cyc, wmr, acc = res[k]
            ok = (cls == int(e[1])) and (acc == [int(x) for x in e[2:]]) and (wmr == st["wmem_reads"])
            if not ok:
                mism.append({"sample": g, "rtl_class": cls, "ref_class": int(e[1]),
                             "rtl_wm_reads": wmr, "ref_wm_reads": st["wmem_reads"]})
            rows.append({"index": st["index"], "label": st["label"], "pred": cls, "cycles": cyc,
                         "wm_reads": wmr, "phases": dict(zip(PHASES, ph.get(k, []))),
                         "in_events": st["in_events"], "hid_spikes": st["hid_spikes"],
                         "sop_total": st["sop_total"]})
    cyc = np.array([r["cycles"] for r in rows])
    out = {"n_checked": len(rows), "n_expected": meta["n_samples"], "mismatches": len(mism),
           "mismatch_detail": mism[:20], "bit_exact": len(mism) == 0 and len(rows) == meta["n_samples"],
           "cycles_mean": float(cyc.mean()) if len(cyc) else None,
           "cycles_std": float(cyc.std()) if len(cyc) else None,
           "cycles_min": int(cyc.min()) if len(cyc) else None,
           "cycles_max": int(cyc.max()) if len(cyc) else None,
           "per_sample": rows}
    json.dump(out, open(os.path.join(rundir, f"check_{tag}.json"), "w"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_sample", "mismatch_detail")}))
    if mism:
        print("MISMATCH", mism[:5])
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split(sys.argv[2], int(sys.argv[3]))
    else:
        check(sys.argv[2], sys.argv[3], int(sys.argv[4]), *(sys.argv[5:6]))
