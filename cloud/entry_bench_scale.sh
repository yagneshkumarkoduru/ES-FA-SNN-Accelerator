#!/bin/bash
# Neuron-count ladder pilot: throughput and peak memory at about 50k, 500k and 5M neurons (synthetic spikes).
set -euo pipefail
cd /opt/run/code/experiments/shd_sota
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$RUN_OUT/gpu.txt"
python3 bench_scale.py --out "$RUN_OUT/bench_scale.json" ${BENCH_ARGS:-} 2>&1 | tee "$RUN_OUT/bench.log"
python3 -c "import json;r=json.load(open('$RUN_OUT/bench_scale.json'));json.dump({'status':'done','rows':len(r['rows'])},open('$RUN_OUT/summary.json','w'))"
