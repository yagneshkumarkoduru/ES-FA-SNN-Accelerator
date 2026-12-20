#!/bin/bash
# Generic batch entry: runs the jobs listed in $JOBS (tag<TAB>train.py args)
# with $CONC concurrent jobs on the GPU, then writes summary.json.
# Invoked from a one-line wrapper that sets JOBS and CONC.
set -euo pipefail
: "${JOBS:?}" "${CONC:?}"
. /opt/run/code/cloud/sota_common.sh
cp "/opt/run/code/$JOBS" "$RUN_OUT/jobs.tsv"
run_jobs "$RUN_OUT/jobs.tsv" "$CONC"
python3 - <<'PY'
import json, os, glob, statistics as st
out = os.environ["RUN_OUT"]
rows = {}
for f in sorted(glob.glob(out + "/results/*/seed_*.json")):
    d = json.load(open(f))
    secs = [h["seconds"] for h in d["history"]]
    key = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)[:-5]
    rows[key] = {"status": d["status"], "params": d["params"]["total"],
                 "sec_per_epoch_median": st.median(secs) if secs else None, "epochs_done": len(secs),
                 "selected": d.get("selected"), "val_final_policy": d.get("val_final_policy"),
                 "val_policy_screen": d.get("val_policy_screen"), "test": d.get("test")}
json.dump({"batch": os.environ.get("JOBS"), "commit": os.environ.get("ESFA_GIT_COMMIT"),
           "gpu": open(out + "/gpu.txt").read(), "runs": rows}, open(out + "/summary.json", "w"), indent=1)
print(json.dumps({k: (v["status"], (v["selected"] or {}).get("val_acc"), (v["test"] or {}).get("acc")) for k, v in rows.items()}, indent=0))
PY
