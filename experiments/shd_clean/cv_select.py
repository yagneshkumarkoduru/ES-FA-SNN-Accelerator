"""Speaker-fold cross-validation selection of configuration and checkpoint rule.

Rule (fixed before any test read, see docs/CLEAN_PROTOCOL.md section 4):
for each configuration (result tag) trained once on each of the 5 speaker
folds, average the per-epoch EMA validation accuracy over the folds,
restrict to the epochs in which the model is deployable (delays hardened,
integer mode for QAT runs), and smooth with a centred 5-epoch moving average.
The configuration score is the maximum of that curve and E* is its argmax.
The chosen configuration is the one with the highest score; its final runs
deploy the EMA weights of epoch E* (no per-run selection).

    python experiments/shd_clean/cv_select.py results/shd_clean_small/screen3/results
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import git_state, now_iso, write_json  # noqa: E402


def main() -> int:
    root = Path(sys.argv[1])
    out = {"generated": now_iso(), "git": git_state(), "rule": __doc__.split("Rule")[1].split("python")[0].strip(),
           "configs": {}}
    for tag_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(tag_dir.glob("seed_*.json"))]
        runs = [r for r in runs if r.get("status") == "done" and r["split"].get("val_fold") is not None]
        folds = sorted(r["split"]["val_fold"] for r in runs)
        if len(set(folds)) < 5:
            print(f"{tag_dir.name}: only folds {folds}, skipped")
            continue
        n_ep = min(len(r["history"]) for r in runs)
        start = max(r["selection"]["eligible_from_epoch"] for r in runs)  # 1-based
        curves = np.array([[h["ema_val_acc"] if h["ema_val_acc"] is not None else np.nan
                            for h in r["history"][:n_ep]] for r in runs], dtype=float)
        mean = np.nanmean(curves, axis=0)
        k = 5
        sm = np.full_like(mean, np.nan)
        for i in range(start - 1, n_ep):
            lo, hi = max(start - 1, i - k // 2), min(n_ep, i + k // 2 + 1)
            sm[i] = np.nanmean(mean[lo:hi])
        e_star = int(np.nanargmax(sm)) + 1
        per_fold_at_e = {int(r["split"]["val_fold"]): r["history"][e_star - 1]["ema_val_acc"] for r in runs}
        out["configs"][tag_dir.name] = {
            "params": runs[0]["params_inference"]["total"],
            "folds": folds,
            "eligible_from_epoch": start,
            "score_smoothed_mean_ema_val": round(float(np.nanmax(sm)), 4),
            "e_star": e_star,
            "ema_val_at_e_star_per_fold": per_fold_at_e,
            "ema_val_last_epoch_mean": round(float(mean[n_ep - 1]), 4),
            "per_run_best_val_mean_(optimistic)": round(float(np.mean([r["selected"]["val_acc"] for r in runs])), 4),
            "int_exact_val_mean_at_per_run_selection": round(float(np.mean([r["int_exact_val"]["acc"] for r in runs])), 4),
            "val_rate_mean": round(float(np.mean([r["history"][e_star - 1]["val_rate"] for r in runs])), 4),
        }
    if out["configs"]:
        best = max(out["configs"], key=lambda t: out["configs"][t]["score_smoothed_mean_ema_val"])
        out["chosen"] = {"tag": best, "e_star": out["configs"][best]["e_star"]}
    for t, c in out["configs"].items():
        print(f"{t:<36} params {c['params']:>6} score {c['score_smoothed_mean_ema_val']*100:6.2f} "
              f"E* {c['e_star']:>3} last {c['ema_val_last_epoch_mean']*100:6.2f} rate {c['val_rate_mean']:.3f}")
    print("chosen:", out.get("chosen"))
    write_json(root.parent / "cv_selection.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
