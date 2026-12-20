#!/bin/bash
# Final-phase entry. Env (set by a one-line wrapper):
#   POOL_JOBS  : tsv of seed-pool runs (each reads test once)       [optional]
#   POOL_FROM  : space-separated S3 run prefixes whose results/ckpt  [optional]
#                are fetched first (pools trained on other instances)
#   POOL_TAGS  : result tags forming the committee pool
#   KD_K       : teacher committee size (greedy on validation), 0 = no students
#   KD_JOBS    : tsv of student runs; the token __TEACHERS__ is replaced by the
#                teacher checkpoint paths
#   FULL_JOBS  : tsv of full-train runs                               [optional]
#   CONC       : concurrent jobs
set -euo pipefail
: "${CONC:?}" "${POOL_TAGS:?}"
. /opt/run/code/cloud/sota_common.sh
B=s3://esfa-shd-runs-969739653654/research/esfa-sota
for p in ${POOL_FROM:-}; do
  aws s3 sync "$B/$p/out/results" "$RES" --only-show-errors
  aws s3 sync "$B/$p/out/ckpt" "$CK" --only-show-errors
done
if [ -n "${POOL_JOBS:-}" ]; then cp "/opt/run/code/$POOL_JOBS" "$RUN_OUT/pool_jobs.tsv"; run_jobs "$RUN_OUT/pool_jobs.tsv" "$CONC"; fi
DIRS=""; for t in $POOL_TAGS; do DIRS="$DIRS $RES/$t"; done
mkdir -p "$RUN_OUT/committee"
python3 experiments/shd_sota/committee.py $DIRS --out "$RUN_OUT/committee/pool_committee.json" > "$RUN_OUT/committee/pool_committee.txt"
if [ "${KD_K:-0}" -gt 0 ]; then
  TEACH=$(python3 - "$RUN_OUT/committee/pool_committee.json" "$KD_K" "$CK" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); k = sys.argv[2]; ck = sys.argv[3]
mem = r["committees"][k]["val_greedy"]["members"]
print(" ".join(f"{ck}/{m}.pt" for m in mem))
PY
)
  echo "teachers: $TEACH" | tee "$RUN_OUT/committee/teachers.txt"
  sed "s|__TEACHERS__|$TEACH|g" "/opt/run/code/$KD_JOBS" > "$RUN_OUT/kd_jobs.tsv"
  run_jobs "$RUN_OUT/kd_jobs.tsv" "$CONC"
fi
if [ -n "${FULL_JOBS:-}" ]; then cp "/opt/run/code/$FULL_JOBS" "$RUN_OUT/full_jobs.tsv"; run_jobs "$RUN_OUT/full_jobs.tsv" "$CONC"; fi
python3 - <<'PY'
import json, os, glob
out = os.environ["RUN_OUT"]
rows = {}
for f in sorted(glob.glob(out + "/results/*/seed_*.json")):
    d = json.load(open(f))
    rows[os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)[:-5]] = {
        "status": d["status"], "mode": d.get("mode"), "selected": d.get("selected"),
        "val_final_policy": d.get("val_final_policy"), "test": d.get("test")}
json.dump({"commit": os.environ.get("ESFA_GIT_COMMIT"), "gpu": open(out + "/gpu.txt").read(), "runs": rows},
          open(out + "/summary.json", "w"), indent=1)
PY
