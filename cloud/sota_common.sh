#!/bin/bash
# Shared setup for the research/esfa-sota cloud entries (sourced, not run).
cd /opt/run/code
export ESFA_GIT_COMMIT=$(python3 -c "import tarfile;print(tarfile.open('/opt/run/code.tgz').pax_headers.get('comment',''))")
export ESFA_GIT_BRANCH=research/esfa-sota
echo "commit $ESFA_GIT_COMMIT"
python3 -c "import h5py" 2>/dev/null || pip install -q h5py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$RUN_OUT/gpu.txt"
python3 -c "import torch;print(torch.__version__, torch.version.cuda)" | tee -a "$RUN_OUT/gpu.txt"
export CACHE=/opt/run/cache RES=$RUN_OUT/results CK=$RUN_OUT/ckpt
mkdir -p "$RES" "$CK" "$RUN_OUT/logs"
python3 - <<'PY'
import sys, os
sys.path.insert(0, "experiments/shd_clean")
from data import load_split
for spec in os.environ.get("CACHES", "10:5").split():
    dt, pool = spec.split(":")
    for s in ("train", "test"):
        a = load_split(os.environ["RUN_DATA"], s, float(dt), 1000.0, int(pool), "/opt/run/cache")
        print(s, dt, pool, tuple(a.x.shape))
PY
TRAIN="python3 experiments/shd_sota/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK"
# run_jobs FILE N : run each line of FILE (tag<TAB>args) with N concurrent jobs
run_jobs() {
  local f=$1 n=$2
  awk -F'\t' -v T="$TRAIN" -v L="$RUN_OUT/logs" '{printf "%s %s > %s/%s.log 2>&1 || echo FAILED %s\n", T, $2, L, $1, $1}' "$f" > "$f.cmd"
  xargs -P "$n" -I{} -d '\n' bash -c '{}' < "$f.cmd"
}
