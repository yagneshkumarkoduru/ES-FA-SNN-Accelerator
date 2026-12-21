"""Summarise the iCE40UP5K fit (Yosys + nextpnr-ice40 logs) into JSON."""
import glob
import json
import os
import re
import sys
import datetime


def main(run_dir, out, cmd):
    stat = open(os.path.join(run_dir, "yosys_ice40_stat.txt")).read()
    cells = {m.group(2): int(m.group(1)) for m in re.finditer(r"^\s+(\d+)\s+(SB_\w+)", stat, re.M)}
    seeds = []
    for log in sorted(glob.glob(os.path.join(run_dir, "nextpnr_s*.log"))):
        txt = open(log).read()
        s = int(re.search(r"nextpnr_s(\d+)\.log", log).group(1))
        util = {m.group(1): [int(m.group(2)), int(m.group(3))]
                for m in re.finditer(r"Info:\s+(\w+):\s+(\d+)/\s*(\d+)", txt)}
        fm = re.findall(r"Max frequency for clock '([^']+)': ([0-9.]+) MHz \((PASS|FAIL) at ([0-9.]+) MHz\)", txt)
        fmax, verdict, target = (float(fm[-1][1]), fm[-1][2], float(fm[-1][3])) if fm else (None, None, None)
        seeds.append({"seed": s, "fmax_mhz": fmax, "target_mhz": target, "timing": verdict,
                      "utilisation": util})
    vers = open(os.path.join(run_dir, "tool_versions.txt")).read().strip().splitlines()
    f = [x["fmax_mhz"] for x in seeds if x["fmax_mhz"]]
    res = {
        "label": "SIMULATION (open-source FPGA flow: synthesis + place and route + static timing; no board)",
        "device": "iCE40UP5K-SG48", "top": "esfa_top_ice40 (esfa_core P=%s, ADAPT=%s; %d SB_SPRAM256KA weight memory)" % (
            os.environ.get("LANES", "8"), os.environ.get("ADAPT", "0"), cells.get("SB_SPRAM256KA", 0)),
        "yosys_cells": cells, "seeds": seeds,
        "fmax_mhz_min": min(f), "fmax_mhz_max": max(f), "fmax_mhz_mean": sum(f) / len(f),
        "all_pass_at_target": all(x["timing"] == "PASS" for x in seeds),
        "tool_versions": vers, "command": cmd,
        "date": datetime.date.today().isoformat(),
    }
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("fmax_mhz_min", "fmax_mhz_max", "all_pass_at_target")}))
    print(seeds[0]["utilisation"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], " ".join(sys.argv[3:]))
