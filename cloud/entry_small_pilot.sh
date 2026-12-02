#!/bin/bash
# Pilot for the small (<= 50k parameter) clean-protocol SHD model.
# Proves the pipeline end to end on the instance and measures seconds per epoch
# for the candidate architectures, with and without CUDA graphs, and with 4
# concurrent jobs. Every job is a screening run (--no-test): the test file is
# never evaluated in the pilot.
set -euo pipefail
cd /opt/run/code
export ESFA_GIT_COMMIT=$(python3 -c "import tarfile;print(tarfile.open('/opt/run/code.tgz').pax_headers.get('comment',''))")
export ESFA_GIT_BRANCH=research/esfa-clean
echo "commit $ESFA_GIT_COMMIT"
python3 -c "import h5py" 2>/dev/null || pip install -q h5py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$RUN_OUT/gpu.txt"
python3 -c "import torch;print(torch.__version__, torch.version.cuda)" | tee -a "$RUN_OUT/gpu.txt"
CACHE=/opt/run/cache
RES=$RUN_OUT/results
CK=$RUN_OUT/ckpt
mkdir -p "$RES" "$RUN_OUT/logs"
# build the binned cache once (parallel jobs would race on it)
python3 - <<'PY'
import sys, os
sys.path.insert(0, "experiments/shd_clean")
from data import load_split
for s in ("train", "test"):
    a = load_split(os.environ["RUN_DATA"], s, 10.0, 1000.0, 5, "/opt/run/cache")
    print(s, tuple(a.x.shape))
PY
COMMON="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK --no-test --ema 0.995 --aug-ch-shift 2 --aug-time-stretch 0.1 --aug-drop-ch 0.05"
run() { local tag=$1; shift; echo "[pilot] $tag $*"; $COMMON --tag "$tag" "$@" > "$RUN_OUT/logs/$tag.log" 2>&1 || echo "[pilot] $tag FAILED"; tail -2 "$RUN_OUT/logs/$tag.log"; }
# sequential, one job on the GPU
run pA_graph  --hidden 128 --no-delays --epochs 4 --cuda-graph
run pA_eager  --hidden 128 --no-delays --epochs 3
run pB_graph  --hidden 112 --epochs 4 --cuda-graph
run pC_graph  --hidden 96,96 --no-delays --epochs 4 --cuda-graph
run pD_graph  --hidden 72,72 --epochs 4 --cuda-graph
run pA_qat    --hidden 128 --no-delays --epochs 4 --cuda-graph --qat --qat-start 0.5
# 4 concurrent jobs
for s in 1 2 3 4; do
  $COMMON --tag pC_conc4 --seed $s --hidden 96,96 --no-delays --epochs 4 --cuda-graph > "$RUN_OUT/logs/pC_conc4_$s.log" 2>&1 &
done
wait
python3 - <<'PY'
import json, os, glob, statistics as st
res = os.path.join(os.environ["RUN_OUT"], "results")
rows = {}
for f in sorted(glob.glob(res + "/*/seed_*.json")):
    d = json.load(open(f))
    secs = [h["seconds"] for h in d["history"]]
    key = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)
    rows[key] = {"status": d["status"], "params": d["params_inference"]["total"],
                 "sec_per_epoch_all": secs, "sec_per_epoch_median_after_first": st.median(secs[1:]) if len(secs) > 1 else secs[0],
                 "last_val_acc": d["history"][-1]["val_acc"], "last_ema_val_acc": d["history"][-1].get("ema_val_acc"),
                 "int_exact_val_acc": d.get("int_exact_val", {}).get("acc"), "test_evaluated": d.get("test", {}).get("evaluated_once")}
gpu = open(os.path.join(os.environ["RUN_OUT"], "gpu.txt")).read()
json.dump({"pilot": "shd small clean", "commit": os.environ.get("ESFA_GIT_COMMIT"), "gpu": gpu, "runs": rows},
          open(os.path.join(os.environ["RUN_OUT"], "summary.json"), "w"), indent=1)
print(json.dumps(rows, indent=1))
PY
