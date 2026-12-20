"""Copy the small result artifacts of a silicon run into results/silicon with
provenance (command, git commit, tool versions, environment, date). Large
files (VCD, DEF, ODB, netlists, SPEF) stay in the scratch run directory."""
import argparse
import datetime
import json
import os
import platform
import re
import subprocess


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def tool_versions():
    e = os.environ
    eda = e.get("ESFA_EDA", os.path.expanduser("~/esfa_eda"))
    return {
        "yosys": sh(f"{eda}/env_tools/bin/yosys -V"),
        "iverilog": sh(f"{eda}/env_tools/bin/iverilog -V 2>&1 | head -1"),
        "verilator": sh(f"{eda}/env_tools/bin/verilator --version"),
        "openroad": sh(f"{eda}/env_or/bin/openroad -version 2>/dev/null | head -1"),
        "opensta": sh(f"{e.get('STA', os.path.expanduser('~/opensta-src/build/sta'))} -version"),
        "pdk": "sky130A via volare " + sh(f"ls {eda}/pdk/volare/sky130/versions 2>/dev/null | head -1"),
        "orfs_platform_commit": sh(f"git -C {eda}/orfs log -1 --format=%H"),
        "python": platform.python_version(),
        "numpy": __import__("numpy").__version__,
        "host": f"{platform.system()} {platform.release()} (WSL2), CPU only",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="json produced by a run")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--command", required=True)
    ap.add_argument("--label", required=True, help="SIMULATION / MODEL ...")
    ap.add_argument("--extra", nargs="*", default=[], help="small text reports to embed (path)")
    ap.add_argument("--drop-per-sample", action="store_true")
    a = ap.parse_args()
    d = json.load(open(a.src))
    if a.drop_per_sample and "per_sample" in d:
        d["per_sample_n"] = len(d["per_sample"])
        del d["per_sample"]
    repo = os.path.dirname(os.path.abspath(a.dst))
    d["provenance"] = {
        "label": a.label,
        "command": a.command,
        "git_commit": sh(f"git -C '{repo}' rev-parse HEAD"),
        "date": datetime.date.today().isoformat(),
        "dataset": "SHD test split (shd_test.h5, sha256 47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3)",
        "tools": tool_versions(),
    }
    for p in a.extra:
        if os.path.exists(p):
            txt = open(p).read()
            txt = re.sub(r"/home/[^\s]+/", "<run>/", txt)
            d.setdefault("reports", {})[os.path.basename(p)] = txt
    os.makedirs(os.path.dirname(a.dst), exist_ok=True)
    json.dump(d, open(a.dst, "w"), indent=1)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
