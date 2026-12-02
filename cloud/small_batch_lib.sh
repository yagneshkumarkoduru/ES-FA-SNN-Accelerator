# Sourced by the cloud/entry_small_*.sh entry scripts (the entry is shipped
# separately by the launcher; this file arrives with the code archive).
# Provides: setup_env, build_cache, run_queue <queue file> <jobs>, finish <stage name>
setup_env() {
  cd /opt/run/code
  export ESFA_GIT_COMMIT
  ESFA_GIT_COMMIT=$(python3 -c "import tarfile;print(tarfile.open('/opt/run/code.tgz').pax_headers.get('comment',''))")
  export ESFA_GIT_BRANCH=research/esfa-clean
  echo "commit $ESFA_GIT_COMMIT"
  python3 -c "import h5py" 2>/dev/null || pip install -q h5py
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$RUN_OUT/gpu.txt"
  python3 -c "import torch;print(torch.__version__, torch.version.cuda)" | tee -a "$RUN_OUT/gpu.txt"
  export CACHE=/opt/run/cache RES=$RUN_OUT/results CK=$RUN_OUT/ckpt
  mkdir -p "$RES" "$RUN_OUT/logs"
}

build_cache() {
  python3 - <<'PY'
import os, sys
sys.path.insert(0, "experiments/shd_clean")
from data import load_split
for s in ("train", "test"):
    a = load_split(os.environ["RUN_DATA"], s, 10.0, 1000.0, 5, "/opt/run/cache")
    print(s, tuple(a.x.shape))
PY
}

run_queue() {  # $1 queue file, $2 concurrent jobs
  python3 experiments/shd_clean/queue_runner.py --lock /tmp/gpu.lock --task esfa-small --jobs "$2" \
    --poll 5 --log-dir "$RUN_OUT/logs" "$1"
}

finish() {  # $1 stage name
  python3 experiments/shd_clean/aggregate.py "$RES" | tee "$RUN_OUT/aggregate.txt" || true
  STAGE="$1" python3 - <<'PY'
import glob, json, os
res = os.path.join(os.environ["RUN_OUT"], "results")
runs = {}
for f in sorted(glob.glob(res + "/*/seed_*.json")):
    d = json.load(open(f))
    key = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)
    h = d.get("history", [])
    runs[key] = {"status": d.get("status"), "params": d.get("params_inference", {}).get("total"),
                 "epochs_done": len(h), "median_sec_per_epoch": sorted(x["seconds"] for x in h)[len(h) // 2] if h else None,
                 "selected": d.get("selected"), "test": d.get("test"),
                 "int_exact_val_acc": d.get("int_exact_val", {}).get("acc")}
json.dump({"stage": os.environ["STAGE"], "commit": os.environ.get("ESFA_GIT_COMMIT"), "runs": runs},
          open(os.path.join(os.environ["RUN_OUT"], "summary.json"), "w"), indent=1)
PY
  # checkpoints stay in S3 only; drop the binned cache copy
  rm -rf /opt/run/cache
}
