"""Single-model statistics and committees built from validation scores only.

Input: one or more result folders written by train.py (seed_<s>.json and
seed_<s>_probs.npz). Every member's test probabilities come from its single
test evaluation under the fixed policy; nothing here reads the test file.

For each committee size N:
* first_n      : the N lowest seeds, no selection at all;
* val_top      : the N members with the highest validation accuracy;
* val_greedy   : greedy forward selection on validation accuracy (tie: NLL);
* subsets_mean : mean +/- SD of test accuracy over every N-subset of the pool
                 (the expected value of an unselected committee; no subset is
                 singled out).
The committee output is the mean of the members' class probabilities, either
as stored ("prob") or after per-member temperature scaling fitted on the
validation NLL ("tscale"; members of different families differ strongly in
calibration: time-averaged-softmax DA-SNN outputs are nearly flat, SSA outputs
are sharp). For each size the reported headline uses the rule with the higher
validation accuracy of its greedy committee.
Folders from full-train runs have no validation scores: only first_n and
subsets_mean are produced for them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shd_clean"))


def _load(dirs: Sequence[Path]) -> List[Dict[str, object]]:
    pool = []
    for d in dirs:
        for js in sorted(Path(d).glob("seed_*.json")):
            rec = json.loads(js.read_text())
            npz = js.with_name(js.stem + "_probs.npz")
            if rec.get("status") != "done" or not rec.get("test", {}).get("evaluated_once") or not npz.exists():
                continue
            z = np.load(npz)
            pool.append({"name": f"{Path(d).name}/seed_{rec['seed']}", "seed": int(rec["seed"]),
                         "test_acc": float(rec["test"]["acc"]),
                         "val_acc": float(rec["val_final_policy"]["acc"]) if "val_final_policy" in rec else None,
                         "val_nll": float(rec["val_final_policy"]["nll"]) if "val_final_policy" in rec else None,
                         "vp": z["val_probs"] if "val_probs" in z else None, "vy": z["val_y"] if "val_y" in z else None,
                         "tp": z["test_probs"], "ty": z["test_y"]})
    pool.sort(key=lambda m: (m["seed"], m["name"]))
    return pool


def _acc(p: np.ndarray, y: np.ndarray) -> float:
    return float((p.argmax(1) == y).mean())


def _nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-8, None)).mean())


def _committee_test(members: List[Dict[str, object]]) -> float:
    return _acc(np.mean([m["tp"] for m in members], 0), members[0]["ty"])


def _temper(p: np.ndarray, temp: float) -> np.ndarray:
    lg = np.log(np.clip(p, 1e-12, None)) / temp
    lg -= lg.max(1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(1, keepdims=True)


def _fit_temperature(vp: np.ndarray, vy: np.ndarray) -> float:
    grid = np.exp(np.linspace(np.log(0.005), np.log(10.0), 200))
    return float(min(grid, key=lambda tt: _nll(_temper(vp, tt), vy)))


def calibrate(pool: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Copy of the pool with probabilities temperature-scaled per member (fit on validation only)."""
    out = []
    for m in pool:
        tt = _fit_temperature(m["vp"], m["vy"])
        out.append({**m, "temperature": tt, "vp": _temper(m["vp"], tt), "tp": _temper(m["tp"], tt)})
    return out


def build(dirs, sizes: Sequence[int] = (1, 3, 5, 7), max_subsets: int = 20000, combine: str = "both") -> Dict[str, object]:
    """combine: 'prob', 'tscale', or 'both' (headline per size chosen on validation)."""
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    pool = _load(dirs)
    has_val = all(m["vp"] is not None for m in pool) and len(pool) > 0
    if combine == "both" and has_val:
        rp = _build_pool(pool, sizes, max_subsets)
        rt = _build_pool(calibrate(pool), sizes, max_subsets)
        rt["temperatures"] = {m["name"]: round(m["temperature"], 4) for m in calibrate(pool)}
        head = {}
        for k in rp["committees"]:
            vp_ = rp["committees"][k].get("val_greedy", {}).get("val_acc", -1)
            vt_ = rt["committees"][k].get("val_greedy", {}).get("val_acc", -1)
            pick = "tscale" if vt_ > vp_ else "prob"
            src = rt if pick == "tscale" else rp
            head[k] = {"rule": pick, "rule_chosen_by": "validation accuracy of the greedy committee",
                       "val_greedy": src["committees"][k]["val_greedy"], "first_n": src["committees"][k]["first_n"],
                       "subsets_mean": src["committees"][k].get("subsets_mean")}
        return {**rp, "prob": rp["committees"], "tscale": rt["committees"], "temperatures": rt["temperatures"],
                "headline": head}
    if combine == "tscale" and has_val:
        pool = calibrate(pool)
    return _build_pool(pool, sizes, max_subsets)


def _build_pool(pool: List[Dict[str, object]], sizes: Sequence[int], max_subsets: int) -> Dict[str, object]:
    n = len(pool)
    tests = np.array([m["test_acc"] for m in pool])
    has_val = all(m["vp"] is not None for m in pool) and n > 0
    res: Dict[str, object] = {
        "label": "MEASURED (committee of measured runs; members and weights chosen on validation only)",
        "pool": [{"name": m["name"], "val_acc": m["val_acc"], "test_acc": m["test_acc"]} for m in pool],
        "single": {"n_seeds": n, "mean": float(tests.mean()) if n else None,
                   "sd": float(tests.std(ddof=1)) if n > 1 else None,
                   "min": float(tests.min()) if n else None, "max_best_seed": float(tests.max()) if n else None},
        "committees": {},
    }
    if has_val:
        vbest = max(pool, key=lambda m: (m["val_acc"], -m["val_nll"]))
        res["single"]["val_selected"] = {"name": vbest["name"], "val_acc": vbest["val_acc"], "test_acc": vbest["test_acc"]}
        vals = np.array([m["val_acc"] for m in pool])
        res["single"]["val_mean"] = float(vals.mean())
    for k in sizes:
        if k > n:
            continue
        entry: Dict[str, object] = {}
        first = pool[:k]
        entry["first_n"] = {"members": [m["name"] for m in first], "test_acc": _committee_test(first)}
        combos = list(itertools.combinations(range(n), k))
        if len(combos) <= max_subsets:
            accs = np.array([_committee_test([pool[i] for i in c]) for c in combos])
            entry["subsets_mean"] = {"n_subsets": len(combos), "mean": float(accs.mean()),
                                     "sd": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0}
        if has_val:
            vy = pool[0]["vy"]
            top = sorted(pool, key=lambda m: (-m["val_acc"], m["val_nll"]))[:k]
            entry["val_top"] = {"members": [m["name"] for m in top],
                                "val_acc": _acc(np.mean([m["vp"] for m in top], 0), vy), "test_acc": _committee_test(top)}
            chosen: List[Dict[str, object]] = []
            rest = list(pool)
            while len(chosen) < k:
                def key(m):
                    p = np.mean([c["vp"] for c in chosen + [m]], 0)
                    return (_acc(p, vy), -_nll(p, vy))
                pick = max(rest, key=key)
                chosen.append(pick)
                rest.remove(pick)
            p = np.mean([c["vp"] for c in chosen], 0)
            entry["val_greedy"] = {"members": [m["name"] for m in chosen], "val_acc": _acc(p, vy),
                                   "test_acc": _committee_test(chosen)}
        res["committees"][str(k)] = entry
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--sizes", default="1,3,5,7")
    p.add_argument("--combine", default="both", choices=["both", "prob", "tscale"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    from common import now_iso, write_json
    res = build(a.dirs, tuple(int(s) for s in a.sizes.split(",")), combine=a.combine)
    res["inputs"] = [d.name for d in a.dirs]
    res["date"] = now_iso()
    write_json(a.out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "pool"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
