"""Combine gate-level power (OpenSTA + simulation VCD) of the esfa_core block
with the weight-SRAM energy from the OpenRAM macro liberty into per-inference
energy / latency numbers. Everything produced here is SIMULATION (core) or
MODEL (SRAM access-count x liberty energy, extrapolation to the full test set).
"""
import argparse
import json
import os
import re

import numpy as np


def parse_sta(path):
    out = {}
    for ln in open(path):
        p = ln.split()
        if p and p[0] in ("Sequential", "Combinational", "Clock", "Macro", "Pad", "Total") and len(p) >= 5:
            try:
                out[p[0]] = {"internal": float(p[1]), "switching": float(p[2]),
                             "leakage": float(p[3]), "total": float(p[4])}
            except ValueError:
                pass
    return out


def parse_annot(path):
    txt = open(path).read() if os.path.exists(path) else ""
    return txt.strip()


def sram_lib(path):
    txt = open(path).read()
    leak = float(re.search(r"cell_leakage_power\s*:\s*([0-9.eE+-]+)", txt).group(1))
    lu = re.search(r'leakage_power_unit\s*:\s*"1(\w+)"', txt).group(1)
    leak_w = leak * {"mW": 1e-3, "uW": 1e-6, "nW": 1e-9, "W": 1.0}[lu]
    # clk0 internal power when the port is selected for a read (!csb0 & web0)
    m = re.search(r'when\s*:\s*"!csb0 & web0";\s*rise_power\(scalar\)\{\s*values\("([0-9.eE+-]+)"\);\s*\}\s*'
                  r'fall_power\(scalar\)\{\s*values\("([0-9.eE+-]+)"\);', txt)
    rise, fall = float(m.group(1)), float(m.group(2))
    cap = re.search(r"capacitive_load_unit\s*\(\s*1\s*,\s*(\w+)\s*\)", txt).group(1)
    e_unit = {"pf": 1e-12, "ff": 1e-15}[cap.lower()]  # x 1 V^2
    area = float(re.search(r"^\s*area\s*:\s*([0-9.]+)", txt, re.M).group(1))
    return {"leakage_w": leak_w, "e_read_j": (rise + fall) * e_unit, "rise_pj": rise, "fall_pj": fall,
            "area_um2": area, "lib": os.path.basename(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-dir", required=True)
    ap.add_argument("--stim", required=True)
    ap.add_argument("--clk-ns", type=float, required=True)
    ap.add_argument("--sram-lib", required=True)
    ap.add_argument("--sram-words", type=int, default=256)
    ap.add_argument("--full-check", default="", help="check_rtl.json of the full test set run (same weights)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.stim, "meta.json")))
    exp = [ln.split() for ln in open(os.path.join(a.stim, "expected.txt")) if ln.strip()]
    sr = sram_lib(a.sram_lib)
    n_macros = int(np.ceil(meta["wm_depth"] / a.sram_words))
    rows = []
    for s in range(meta["n_samples"]):
        g = open(os.path.join(a.gate_dir, f"gate_{s}.txt")).read().split("\n")
        r = [ln.split() for ln in g if ln.startswith("R ")][0]
        cls, cyc, wmr, acc = int(r[2]), int(r[3]), int(r[4]), [int(x) for x in r[5:]]
        exact = cls == int(exp[s][1]) and acc == [int(x) for x in exp[s][2:]]
        sta = parse_sta(os.path.join(a.gate_dir, f"pwr_{s}.rpt"))
        dur_s = float(open(os.path.join(a.gate_dir, f"vcd_{s}.dur")).read().split()[0])
        tot = sta["Total"]
        p_dyn = tot["internal"] + tot["switching"]
        p_leak = tot["leakage"]
        e_core_dyn = p_dyn * dur_s
        e_core_leak = p_leak * dur_s
        e_sram_dyn = wmr * sr["e_read_j"]
        e_sram_leak = n_macros * sr["leakage_w"] * dur_s
        st = meta["stats"][s]
        rows.append({
            "test_index": st["index"], "label": st["label"], "pred": cls, "bit_exact": exact,
            "cycles": cyc, "latency_us": cyc * a.clk_ns * 1e-3, "vcd_duration_us": dur_s * 1e6,
            "wm_reads": wmr, "in_events": st["in_events"], "hid_spikes": st["hid_spikes"],
            "sop_total": st["sop_total"],
            "core_power_mw": {k: {kk: vv * 1e3 for kk, vv in v.items()} for k, v in sta.items()},
            "e_core_dynamic_uj": e_core_dyn * 1e6, "e_core_leakage_uj": e_core_leak * 1e6,
            "e_sram_dynamic_uj": e_sram_dyn * 1e6, "e_sram_leakage_uj": e_sram_leak * 1e6,
            "e_total_uj": (e_core_dyn + e_core_leak + e_sram_dyn + e_sram_leak) * 1e6,
            "annotation": parse_annot(os.path.join(a.gate_dir, f"pwr_{s}.rpt.annot")),
        })

    def ms(key):
        v = np.array([r[key] for r in rows], float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max())}

    summ = {k: ms(k) for k in ["cycles", "latency_us", "wm_reads", "in_events", "hid_spikes", "sop_total",
                               "e_core_dynamic_uj", "e_core_leakage_uj", "e_sram_dynamic_uj",
                               "e_sram_leakage_uj", "e_total_uj"]}
    e = np.array([r["e_total_uj"] for r in rows])
    sop = np.array([r["sop_total"] for r in rows])
    summ["pj_per_sop_total"] = float((e * 1e6 / sop).mean())
    core = np.array([r["e_core_dynamic_uj"] + r["e_core_leakage_uj"] for r in rows])
    summ["pj_per_sop_core_only"] = float((core * 1e6 / sop).mean())
    out = {"label": a.label, "clk_ns": a.clk_ns, "n_samples": len(rows),
           "all_bit_exact": all(r["bit_exact"] for r in rows),
           "sram": dict(sr, n_macros=n_macros, total_area_mm2=n_macros * sr["area_um2"] * 1e-6),
           "weights": meta["weights"], "cfg": meta["cfg"], "summary": summ, "per_sample": rows}
    if a.full_check:
        fc = json.load(open(a.full_check))
        cyc_full = np.array([r["cycles"] for r in fc["per_sample"]], float)
        wmr_full = np.array([r["wm_reads"] for r in fc["per_sample"]], float)
        # MODEL: per-cycle core energy and per-read SRAM energy from the gate-level subset,
        # applied to the cycle / read counts of every test sample (RTL-exact counts)
        core_per_cycle = float(np.mean(core * 1e-6 / np.array([r["vcd_duration_us"] * 1e-6 / (a.clk_ns * 1e-9)
                                                                  for r in rows])))
        e_full = (core_per_cycle * cyc_full + wmr_full * sr["e_read_j"]
                  + n_macros * sr["leakage_w"] * cyc_full * a.clk_ns * 1e-9) * 1e6
        out["full_test_set_model"] = {
            "label": "MODEL (gate-level per-cycle core energy x RTL-exact cycle counts + SRAM liberty energy x RTL-exact read counts)",
            "n": int(len(cyc_full)), "bit_exact_rtl": fc["bit_exact"],
            "e_total_uj_mean": float(e_full.mean()), "e_total_uj_std": float(e_full.std(ddof=1)),
            "cycles_mean": float(cyc_full.mean()), "cycles_std": float(cyc_full.std(ddof=1)),
            "latency_us_mean": float(cyc_full.mean() * a.clk_ns * 1e-3),
            "latency_us_max": float(cyc_full.max() * a.clk_ns * 1e-3)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("label", "n_samples", "all_bit_exact")}))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
