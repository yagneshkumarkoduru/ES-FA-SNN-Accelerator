"""Aggregate the pre-stated place-tied delay ablation (docs/SOTA_PUSH.md section 5).

Reads the per-run summary.json files (one test read per seed, validation-selected
checkpoint) for the reference pool f_r1 and the three ablation arms, and writes
results/shd_sota/ablation/ablation_table.json with per-seed values, means, sample
SDs, paired differences and an exact two-sided sign-flip permutation p-value over
the 6 paired seeds (2^6 = 64 sign patterns).

Pre-stated decision rule: the place-tied layer is credited with a gain only if the
test mean over 6 seeds exceeds f_r1 by more than the SD of the paired differences.

usage: python experiments/shd_sota/ablation_table.py
"""
import itertools
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
R = os.path.join(ROOT, "results", "shd_sota")
ARMS = {
    "f_r1": ("final/20261202-074755/summary.json", "dense layer 1, channel warp on (reference)"),
    "abl_place": ("ablation/20261202-115328/summary.json", "place-tied layer 1, channel warp on"),
    "abl_place_nowarp": ("ablation/20261202-115349/summary.json", "place-tied layer 1, channel warp off"),
    "abl_dense_nowarp": ("ablation/20261202-115410/summary.json", "dense layer 1, channel warp off"),
}
COMPARISONS = [  # (arm, reference, pre-stated?)
    ("abl_place", "f_r1", True),
    ("abl_place_nowarp", "abl_place", True),
    ("abl_dense_nowarp", "f_r1", True),
    ("abl_place_nowarp", "abl_dense_nowarp", False),
]


def load(path):
    s = json.load(open(os.path.join(R, path)))
    out = {}
    for key, v in s["runs"].items():
        assert v["status"] == "done" and v["test"]["evaluated_once"], key
        seed = int(key.rsplit("_", 1)[1])
        out[seed] = {
            "test": round(100 * v["test"]["acc"], 2),
            "val_selected": round(100 * v["selected"]["val_acc"], 2),
            "val_tta": round(100 * v["val_final_policy"]["acc"], 2),
            "epoch": v["selected"]["epoch"],
            "weights": v["selected"]["weights"],
            "params": v["params"],
            "sec_per_epoch": v["sec_per_epoch_median"],
            "tta": v["test"]["tta"],
        }
    return s["commit"], out


def signflip_p(d):
    obs = abs(sum(d))
    hits = sum(1 for signs in itertools.product((1, -1), repeat=len(d))
               if abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12)
    return hits / 2 ** len(d)


def main():
    arms = {}
    for name, (path, desc) in ARMS.items():
        commit, per = load(path)
        t = [per[s]["test"] for s in sorted(per)]
        v = [per[s]["val_tta"] for s in sorted(per)]
        arms[name] = {"description": desc, "source": f"results/shd_sota/{path}", "code_commit": commit,
                      "params": per[min(per)]["params"], "per_seed": per,
                      "test_mean": round(st.mean(t), 2), "test_sd": round(st.stdev(t), 2),
                      "val_tta_mean": round(st.mean(v), 2), "n": len(t)}
    comps = []
    for a, b, pre in COMPARISONS:
        seeds = sorted(set(arms[a]["per_seed"]) & set(arms[b]["per_seed"]))
        d = [round(arms[a]["per_seed"][s]["test"] - arms[b]["per_seed"][s]["test"], 2) for s in seeds]
        dv = [round(arms[a]["per_seed"][s]["val_tta"] - arms[b]["per_seed"][s]["val_tta"], 2) for s in seeds]
        m, sd = st.mean(d), st.stdev(d)
        comps.append({"arm": a, "reference": b, "pre_stated": pre, "seeds": seeds,
                      "test_diff_per_seed": d, "test_diff_mean": round(m, 2), "test_diff_sd": round(sd, 2),
                      "signflip_p_two_sided": round(signflip_p(d), 4),
                      "val_diff_mean": round(st.mean(dv), 2),
                      "gain_by_prestated_rule": (m > sd) if (a, b) == ("abl_place", "f_r1") else None})
    out = {"protocol": "SHD official test file read once per seed; checkpoint = best speaker-disjoint "
                       "validation accuracy (speakers 6 and 7) over epochs >= 75, raw or EMA; TTA warpshift5 "
                       "fixed on validation; seeds 11-16; all arms share every other setting of f_r1",
           "class": "MEASURED", "arms": arms, "comparisons": comps}
    dst = os.path.join(R, "ablation", "ablation_table.json")
    json.dump(out, open(dst, "w"), indent=1)
    for n, a in arms.items():
        print(f"{n:18s} params {a['params']:7d}  test {a['test_mean']:.2f} +/- {a['test_sd']:.2f}  val(TTA) {a['val_tta_mean']:.2f}")
    for c in comps:
        print(f"{c['arm']} - {c['reference']}: {c['test_diff_mean']:+.2f} +/- {c['test_diff_sd']:.2f} "
              f"(p={c['signflip_p_two_sided']}, val {c['val_diff_mean']:+.2f}, pre-stated {c['pre_stated']})")


if __name__ == "__main__":
    main()
