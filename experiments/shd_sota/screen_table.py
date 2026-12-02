"""Summarise validation-only screening runs per configuration tag.

Reads <dir>/*/seed_*.json (train.py records). Reports, per tag: seeds, epochs
done, selected validation accuracy (mean, each seed), mean of the last-10-epoch
validation accuracy (raw and EMA), and the TTA / delay-form screen. No test
numbers exist in screening runs (--no-test); the script asserts that.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    by = defaultdict(list)
    for d in a.dirs:
        for f in glob.glob(os.path.join(d, "*", "seed_*.json")):
            r = json.load(open(f))
            assert not r.get("test", {}).get("evaluated_once", False), f"screening run read test: {f}"
            by[os.path.basename(os.path.dirname(f))].append(r)
    rows = []
    for tag, rs in sorted(by.items()):
        sel, last10, last10e, ep, scr = [], [], [], [], defaultdict(list)
        for r in rs:
            h = [x for x in r["history"] if "raw_val_acc" in x]
            ep.append(len(r["history"]))
            if r.get("selected"):
                sel.append(r["selected"]["val_acc"])
            if h:
                last10.append(st.mean(x["raw_val_acc"] for x in h[-10:]))
                e = [x["ema_val_acc"] for x in h[-10:] if x.get("ema_val_acc") is not None]
                if e:
                    last10e.append(st.mean(e))
            for k, v in (r.get("val_policy_screen") or {}).items():
                scr[k].append(v)
        rows.append({"tag": tag, "n": len(rs), "epochs_done": ep, "status": [r["status"] for r in rs],
                     "params": rs[0]["params"]["total"],
                     "sel_val_mean": round(st.mean(sel), 4) if sel else None, "sel_val": sel,
                     "last10_raw_mean": round(st.mean(last10), 4) if last10 else None,
                     "last10_ema_mean": round(st.mean(last10e), 4) if last10e else None,
                     "policy_screen_mean": {k: round(st.mean(v), 4) for k, v in scr.items()},
                     "sec_per_epoch": round(st.median(x["seconds"] for r in rs for x in r["history"]), 1)})
    rows.sort(key=lambda r: -(r["sel_val_mean"] or r["last10_raw_mean"] or 0))
    json.dump({"label": "MEASURED (validation only, speakers 6 and 7; test not read)", "rows": rows},
              open(a.out, "w"), indent=1)
    for r in rows:
        print(f"{r['tag']:24s} n={r['n']} ep={r['epochs_done']} sel={r['sel_val_mean']} {r['sel_val']} "
              f"last10 raw={r['last10_raw_mean']} ema={r['last10_ema_mean']} p={r['params']} {r['sec_per_epoch']}s "
              f"tta={ {k: v for k, v in r['policy_screen_mean'].items() if k.startswith('soft')} }")


if __name__ == "__main__":
    main()
