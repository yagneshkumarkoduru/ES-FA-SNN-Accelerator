"""Index every 2026-09/10 SHD cloud run (S3 prefix shd/<run-id>/) from its console
log header and the JSON members of its results zip(s).

Input: a directory laid out as <run-id>/shd_console.log and
<run-id>/shd_results.zip.d/results/<tag>/seed_<s>.json (and shd_results_latest.zip.d),
produced read-only from the bucket (checkpoints were not downloaded).
Output: results/shd_legacy/legacy_runs.json and legacy_runs.md.

Fields that are NOT test accuracy and must never be quoted as such:
best_sel_acc / ema_val_acc / val_acc (random 5 % split of training speakers),
elapsed_s (seconds per epoch), the per-epoch test peak (chosen on test).
Readings recorded here: final_test_acc (final epoch, raw), ema_test_acc,
tta_test_acc (EMA + 8-copy event-drop TTA), int16_test_acc, all at the final
epoch by a fixed rule; best_test_acc with selection == 'val' is the test reading
of the checkpoint picked on the (non-speaker-disjoint) validation split.
Even the fixed-rule readings are not clean: the v13-v23 recipes were developed
while reading the test file every epoch (docs/CLEAN_PROTOCOL.md section 1).

usage: python experiments/legacy_runs_table.py <download_dir>
"""
import glob
import json
import os
import re
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def header(log):
    if not os.path.exists(log):
        return None
    first = None
    for ln in open(log, errors="replace"):
        if ln.startswith("ES-FA SHD"):
            if "hidden=" in ln:
                return ln.strip()
            first = first or ln.strip()
    return first


def seeds_from(zdir):
    out = {}
    for f in glob.glob(os.path.join(zdir, "results", "*", "seed_*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        tag = os.path.basename(os.path.dirname(f))
        hist = d.get("history") or []
        tests = [h.get("test_acc") for h in hist if isinstance(h, dict) and h.get("test_acc") is not None]
        out[(tag, d.get("seed"))] = {
            "tag": tag, "seed": d.get("seed"), "epochs_logged": len(hist), "n_params": d.get("n_params"),
            "final_test_acc": d.get("final_test_acc"), "ema_test_acc": d.get("ema_test_acc"),
            "tta_test_acc": d.get("tta_test_acc"), "int16_test_acc": d.get("int16_test_acc"),
            "val_selected_test_acc": d.get("best_test_acc") if d.get("selection") == "val" else None,
            "selection": d.get("selection"), "best_epoch": d.get("best_epoch"),
            "per_epoch_test_peak_NOT_A_RESULT": max(tests) if tests else None,
            "firing_rate": d.get("ema_firing_rate") or d.get("final_firing_rate"),
        }
    return out


def main(src):
    runs = []
    for rd in sorted(glob.glob(os.path.join(src, "2026*"))):
        rid = os.path.basename(rd)
        hd = header(os.path.join(rd, "shd_console.log"))
        final = seeds_from(os.path.join(rd, "shd_results.zip.d"))
        latest = seeds_from(os.path.join(rd, "shd_results_latest.zip.d"))
        seeds = []
        for k in sorted(set(final) | set(latest), key=lambda x: (x[0], x[1] or 0)):
            rec = dict(final.get(k) or latest[k])
            rec["source"] = "shd_results.zip" if k in final else "shd_results_latest.zip (partial)"
            seeds.append(rec)
        m = re.search(r"SHD (v\d+)", hd or "")
        hid = re.search(r"hidden=(\d+)", hd or "")
        lay = re.search(r"layers=(\d+)", hd or "")
        ep = re.search(r"epochs=(\d+)", hd or "")
        runs.append({"run_id": rid, "version": m.group(1) if m else None, "header": hd,
                     "hidden": int(hid.group(1)) if hid else None, "layers": int(lay.group(1)) if lay else None,
                     "epochs_planned": int(ep.group(1)) if ep else None, "seeds": seeds})
    # fixed-rule pools of the v17 recipe (RSFA + HPI + CSMR), complete runs only
    pools = {}
    for r in runs:
        for s in r["seeds"]:
            if r["version"] == "v17" and s["tta_test_acc"] is not None and s["source"] == "shd_results.zip" \
                    and r["epochs_planned"] and s["epochs_logged"] >= r["epochs_planned"]:
                fields = [x.strip() for x in r["header"].split("|")]
                flags = " ".join(x for x in fields[1:4] if x)
                key = f"v17 {flags} {r['hidden']}x{r['layers']} {r['epochs_planned']} ep"
                pools.setdefault(key, []).append((r["run_id"], s["seed"], s["tta_test_acc"], s["ema_test_acc"],
                                                  s["val_selected_test_acc"]))
    summary = {}
    for k, v in sorted(pools.items()):
        t = [100 * x[2] for x in v]
        e = [100 * x[3] for x in v if x[3] is not None]
        vs = [100 * x[4] for x in v if x[4] is not None]
        summary[k] = {"n": len(v), "members": v,
                      "ema_tta8_final_mean": round(st.mean(t), 2), "ema_tta8_final_sd": round(st.stdev(t), 2) if len(t) > 1 else None,
                      "ema_tta8_final_max": round(max(t), 2),
                      "ema_final_mean": round(st.mean(e), 2) if e else None,
                      "val_selected_mean": round(st.mean(vs), 2) if vs else None}
    out = {"class": "SIMULATION (training on real SHD; test file read every epoch during recipe development: not a clean protocol)",
           "source": "s3 bucket prefix shd/<run-id>/ (console logs and JSON members of results zips; checkpoints not downloaded)",
           "runs": runs, "v17_fixed_rule_pools": summary}
    os.makedirs(os.path.join(ROOT, "results", "shd_legacy"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "shd_legacy", "legacy_runs.json"), "w"), indent=1)
    lines = ["| Run | Version | Hidden x layers | Epochs | Seed | Source | Final raw | EMA | EMA+TTA8 | int16 | Val-picked | Per-epoch test peak (NOT a result) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "" if x is None else f"{100 * x:.2f}"
    for r in runs:
        if not r["seeds"]:
            lines.append(f"| {r['run_id']} | {r['version'] or '?'} | {r['hidden']}x{r['layers']} | {r['epochs_planned']} | - | no results JSON | | | | | | |")
        for s in r["seeds"]:
            lines.append(f"| {r['run_id']} | {r['version'] or '?'} | {r['hidden']}x{r['layers']} | {s['epochs_logged']}/{r['epochs_planned']} | {s['seed']} | "
                         f"{s['source']} | {f(s['final_test_acc'])} | {f(s['ema_test_acc'])} | {f(s['tta_test_acc'])} | {f(s['int16_test_acc'])} | "
                         f"{f(s['val_selected_test_acc'])} | {f(s['per_epoch_test_peak_NOT_A_RESULT'])} |")
    lines += ["", "v17 recipe, complete runs, final-epoch EMA+TTA8 (fixed rule):", ""]
    for k, v in summary.items():
        lines.append(f"- {k}: n={v['n']}, mean {v['ema_tta8_final_mean']} +/- {v['ema_tta8_final_sd']}, max {v['ema_tta8_final_max']}, "
                     f"EMA mean {v['ema_final_mean']}, val-picked mean {v['val_selected_mean']}")
    open(os.path.join(ROOT, "results", "shd_legacy", "legacy_runs.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-len(summary) - 1:]))


if __name__ == "__main__":
    main(sys.argv[1])
