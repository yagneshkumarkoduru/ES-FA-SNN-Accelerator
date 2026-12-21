"""Generate the figures of paper/main.tex from committed result files.

usage (from the repository root, any Python with matplotlib >= 3.5):
    python paper/make_figures.py
Outputs: paper/figures/fig_pools.pdf, fig_ablation.pdf, fig_valtest.pdf (+ .png).
Inputs:  results/shd_sota/final/*/summary.json, results/shd_sota/ablation/*/summary.json
"""
import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})
C_REF, C_OURS, C_GREY = "#1f5fa8", "#c4572a", "#7a7a7a"


def runs():
    rec = {}
    for f in glob.glob(os.path.join(ROOT, "results", "shd_sota", "final", "*", "summary.json")) + \
            glob.glob(os.path.join(ROOT, "results", "shd_sota", "ablation", "*", "summary.json")):
        for k, v in json.load(open(f))["runs"].items():
            if not v.get("test"):
                continue
            tag, seed = k.split("/")
            val = v["val_final_policy"]["acc"] * 100 if v.get("val_final_policy") else None
            rec.setdefault(tag, {})[int(seed.split("_")[1])] = (100 * v["test"]["acc"], val)
    return rec


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def fig_pools(r):
    order = [("f_ssa", "SSA\n(split)"), ("f_r2", "LIF+mixup\n(split, rule)"), ("f_r3", "adLIF 256\n(split)"),
             ("f_r1", "LIF 512\n(split)"), ("f_kd", "LIF 512+KD\n(split)"), ("f_full", "LIF 512\n(full)"),
             ("f_kdfull", "LIF 512+KD\n(full)")]
    fig, ax = plt.subplots(figsize=(5.2, 2.3))
    for i, (tag, lab) in enumerate(order):
        t = [x[0] for x in r[tag].values()]
        col = C_OURS if tag in ("f_r2",) else C_REF
        ax.scatter([i] * len(t), t, s=10, color=col, alpha=0.6, zorder=2)
        ax.errorbar(i + 0.22, st.mean(t), yerr=st.stdev(t), fmt="o", color="k", ms=3, capsize=2, zorder=3)
    for y, lab, dy, va in [(93.79, "SE-adLIF, random 20% val.", 0.05, "bottom"), (93.5, "EventProp, LOSO CV", -0.05, "top")]:
        ax.axhline(y, color=C_GREY, lw=0.6, ls="--", zorder=1)
        ax.text(6.6, y + dy, lab, ha="right", va=va, color=C_GREY, fontsize=6.5)
    ax.axhline(96.5, color=C_GREY, lw=0.6, ls=":", zorder=1)
    ax.text(-0.4, 96.52, "project target 96.5", ha="left", va="bottom", color=C_GREY, fontsize=6.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o[1] for o in order], fontsize=6.5)
    ax.set_ylabel("SHD test accuracy (%)")
    ax.set_ylim(92.0, 96.8)
    save(fig, "fig_pools")


def fig_ablation(r):
    arms = [("f_r1", "dense, warp"), ("abl_place", "place-tied, warp"),
            ("abl_dense_nowarp", "dense, no warp"), ("abl_place_nowarp", "place-tied, no warp")]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    seeds = sorted(r["f_r1"])
    for s in seeds:
        ax.plot([0, 1], [r["f_r1"][s][0], r["abl_place"][s][0]], color=C_GREY, lw=0.5, zorder=1)
        ax.plot([2, 3], [r["abl_dense_nowarp"][s][0], r["abl_place_nowarp"][s][0]], color=C_GREY, lw=0.5, zorder=1)
    for i, (tag, lab) in enumerate(arms):
        t = [r[tag][s][0] for s in seeds]
        ax.scatter([i] * len(t), t, s=10, color=C_OURS if "place" in tag else C_REF, zorder=2)
        ax.errorbar(i + 0.15, st.mean(t), yerr=st.stdev(t), fmt="o", color="k", ms=3, capsize=2, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels([a[1] for a in arms], fontsize=6.5, rotation=15)
    ax.set_ylabel("SHD test accuracy (%)")
    save(fig, "fig_ablation")


def fig_valtest(r):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    groups = [("f_r1", "o"), ("f_r2", "s"), ("f_r3", "^"), ("f_ssa", "v"), ("f_kd", "D"),
              ("abl_place", "P"), ("abl_place_nowarp", "X"), ("abl_dense_nowarp", "*")]
    for tag, m in groups:
        pts = [(v, t) for t, v in r[tag].values() if v is not None]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=m, s=14, label=tag, alpha=0.8)
    ax.set_xlabel("validation accuracy, speakers 6 and 7 (%)")
    ax.set_ylabel("test accuracy (%)")
    ax.legend(fontsize=5.5, ncol=1, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_valtest")


def ours_small():
    """Trained 37.4k integer model on the ADAPT = 1, P = 4 core (iCE40UP5K fit)."""
    conf = json.load(open(os.path.join(ROOT, "results", "silicon", "trained_conformance.json")))
    fit = json.load(open(os.path.join(ROOT, "results", "silicon", "ice40up5k_fit_adapt_p4.json")))
    runs4 = [x for x in conf["runs"] if x["lanes"] == 4 and x["model"] == "F5"]
    assert all(x["bit_exact"] for x in runs4)
    acc = [100 * x["rtl_test_acc"] for x in runs4]
    return {"acc": st.mean(acc), "sd": st.stdev(acc), "lc": fit["seeds"][0]["utilisation"]["ICESTORM_LC"][0]}


def fig_pareto_fpga():
    pub = json.load(open(os.path.join(ROOT, "results", "pareto", "published_shd.json")))["systems"]
    o = ours_small()
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for s in pub:
        hw = s.get("hardware") or {}
        if "luts" not in hw:
            continue
        ax.scatter(hw["luts"], s["acc"], s=22, marker="s", facecolors="none", edgecolors=C_REF, zorder=2)
        ax.annotate(s["short"], (hw["luts"], s["acc"]), fontsize=5.5,
                    xytext=(4, -3), textcoords="offset points", color=C_REF)
    ax.errorbar(o["lc"], o["acc"], yerr=o["sd"], fmt="o", color=C_OURS, ms=4, capsize=2, zorder=3)
    ax.annotate("this work, iCE40UP5K\n(speaker-fold CV, 5 seeds)", (o["lc"], o["acc"]), fontsize=5.5,
                xytext=(6, -20), textcoords="offset points", color=C_OURS)
    ax.set_xscale("log")
    ax.set_xlim(2500, 200000)
    ax.set_ylim(70, 96)
    ax.set_xlabel("logic used (iCE40 LCs or Xilinx LUTs, log scale)")
    ax.set_ylabel("SHD test accuracy (%)")
    save(fig, "fig_pareto_fpga")


def fig_pareto_params(r):
    pub = json.load(open(os.path.join(ROOT, "results", "pareto", "published_shd.json")))["systems"]
    o = ours_small()
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for s in pub:
        if not s.get("params") or s.get("hardware"):
            continue
        held = ("held out" in s["protocol"]) or ("CV" in s["protocol"])
        ax.scatter(s["params"], s["acc"], s=18, marker="^" if held else "v",
                   facecolors=C_REF if held else "none", edgecolors=C_REF, zorder=2)
    pts = {"f_r3": 216064, "f_r1": 690176, "f_kd": 690176, "f_ssa": 155028}
    for tag, n in pts.items():
        t = [x[0] for x in r[tag].values()]
        ax.errorbar(n, st.mean(t), yerr=st.stdev(t), fmt="o", color=C_OURS, ms=3, capsize=2, zorder=3)
    ax.errorbar(37396, o["acc"], yerr=o["sd"], fmt="D", color=C_OURS, ms=3.5, capsize=2, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel("SHD test accuracy (%)")
    ax.scatter([], [], marker="^", color=C_REF, label="published, held-out validation or CV")
    ax.scatter([], [], marker="v", facecolors="none", edgecolors=C_REF, label="published, test-selected or unstated")
    ax.scatter([], [], marker="o", color=C_OURS, label="ours, speaker-disjoint (float, TTA)")
    ax.scatter([], [], marker="D", color=C_OURS, label="ours, integer, runs on the iCE40 core")
    ax.legend(fontsize=5.2, frameon=False, loc="lower right")
    save(fig, "fig_pareto_params")


def fig_oppoints():
    conf = json.load(open(os.path.join(ROOT, "results", "silicon", "trained_conformance.json")))["summary"]
    pts = [("F5", "count input"), ("G3", "count, rate penalty"), ("B1", "binary input"), ("B2", "binary, rate penalty")]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for k, lab in pts:
        c = conf[f"{k}_P4"]
        ax.errorbar(c["sop_mean"] / 1e6, c["acc_mean"], yerr=c["acc_sd"], fmt="o", color=C_OURS, ms=3.5, capsize=2)
        ax.annotate(f"{lab}\n{c['latency_ms_16mhz_mean']:.0f} ms at 16 MHz", (c["sop_mean"] / 1e6, c["acc_mean"]),
                    fontsize=5.5, xytext=(5, -10), textcoords="offset points")
    ax.set_xlabel("synaptic accumulates per utterance (millions)")
    ax.set_ylabel("SHD test accuracy (%)")
    ax.set_xlim(0.4, 2.3)
    save(fig, "fig_oppoints")


if __name__ == "__main__":
    r = runs()
    fig_pools(r)
    fig_ablation(r)
    fig_valtest(r)
    fig_pareto_fpga()
    fig_pareto_params(r)
    fig_oppoints()
    print(sorted(os.listdir(OUT)))
