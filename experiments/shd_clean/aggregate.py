"""Aggregate clean-protocol seed JSONs into per-tag and overall summaries.

    python experiments/shd_clean/aggregate.py results/shd_clean
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import git_state, now_iso, write_json  # noqa: E402


def _ms(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": round(100 * st.mean(vals), 2), "std": round(100 * st.stdev(vals), 2) if len(vals) > 1 else None,
            "n": len(vals), "min": round(100 * min(vals), 2), "max": round(100 * max(vals), 2)}


def summarize(tag_dir: Path) -> Optional[Dict[str, object]]:
    seeds = []
    for f in sorted(tag_dir.glob("seed_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("status") != "done":
            continue
        seeds.append(d)
    if not seeds:
        return None
    test_done = [d for d in seeds if d.get("test", {}).get("evaluated_once")]
    per_seed = []
    for d in seeds:
        t = d.get("test", {})
        per_seed.append({
            "seed": d["seed"], "selected_epoch": d["selected"]["epoch"],
            "val_acc": d["selected"]["val_acc"],
            "test_acc": t.get("acc"), "test_int_exact_acc": t.get("int_exact_acc"),
            "test_tta8_same_weights": t.get("tta8_acc_same_weights"),
            "test_int16_same_weights": t.get("int16_acc_same_weights"),
            "test_rate": t.get("rate"), "sops": t.get("sops_per_sample_first512"),
            "weights": d["selected"].get("weights"),
        })
    first = seeds[0]
    out = {
        "tag": tag_dir.name,
        "label": first.get("label"),
        "n_seeds": len(seeds),
        "params_inference": first.get("params_inference", {}).get("total", first.get("n_params")),
        "weight_memory_kib": first.get("weight_memory_kib"),
        "model_config": first.get("model_config"),
        "split": {k: first["split"][k] for k in ("mode", "val_speakers", "n_train", "n_val")},
        "val_acc_selected": _ms([d["selected"]["val_acc"] for d in seeds]),
        "test_acc": _ms([d["test"]["acc"] for d in test_done]),
        "test_mode": test_done[0]["test"].get("mode") if test_done else None,
        "test_int_exact_acc": _ms([d["test"]["int_exact_acc"] for d in test_done if "int_exact_acc" in d["test"]]),
        "per_seed": per_seed,
        "git_commits": sorted({d["git"]["commit"] for d in seeds}),
        "commands": sorted({d["command"] for d in seeds}),
    }
    return out


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/shd_clean")
    rows = []
    for tag_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        s = summarize(tag_dir)
        if s is None:
            continue
        write_json(tag_dir / "aggregate.json", s)
        rows.append({k: s[k] for k in ("tag", "n_seeds", "params_inference", "weight_memory_kib", "val_acc_selected",
                                       "test_acc", "test_mode", "test_int_exact_acc")})
        v, t = s["val_acc_selected"], s["test_acc"]
        print(f"{s['tag']:<34} n={s['n_seeds']} params={s['params_inference']:>8} "
              f"val {v['mean']}+-{v['std']} test {t['mean']}+-{t['std']} int {s['test_int_exact_acc']['mean']}")
    write_json(root / "summary.json", {"generated": now_iso(), "git": git_state(), "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
