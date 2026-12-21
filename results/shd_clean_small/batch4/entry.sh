#!/bin/bash
# Small-model batch 4 (docs/CLEAN_PROTOCOL.md section 6, fixed before any
# batch-4 test read). One instance, two phases.
# Phase 1 (3 concurrent jobs):
#   * batch-3 finals of the CV-chosen G1 (2x96, E* = 276), pre-registered in
#     section 5: Final A (seeds 1-5, seed s holds out fold s-1) and Final B
#     (seeds 1-5, all 10 training speakers, training stops at E*);
#   * Final A of G3 (1x128 + rate penalty, E* = 300 from screen 4), an extra
#     low-activity operating point for the FPGA core;
#   * screen 5 (validation only, --no-test, folds 0-4, seeds 300 + fold):
#     B1 = F5 with binary input, B2 = G3 with binary input.
# Phase 2: Final A of B1 and of B2 at their own CV epoch E* (cv_select.py on the
#   screen-5 results; the rule is fixed here, nothing is chosen on test).
# Every final reads the test file once at the end.
set -euo pipefail
cd /opt/run/code
. cloud/small_batch_lib.sh
setup_env
build_cache
COMMON="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --ckpt-dir $CK --cuda-graph --epochs 300 --ema 0.995 --aug-ch-shift 4 --aug-time-stretch 0.2 --aug-drop-ch 0.1 --aug-drop-t 0.05 --no-delays --qat --readout-loss softmax_sum"
RATE="--rate-target 0.15 --rate-lambda 2.0"
SCR=$RUN_OUT/screen5
mkdir -p "$SCR"
Q=$RUN_OUT/queue_batch4_phase1.txt
: > "$Q"
for f in 0 1 2 3 4; do
  S="$COMMON --out $SCR --no-test --split fold --val-fold $f --seed $((300+f)) --binary-input"
  echo "$S --tag s5_B1_1x128_sm_bin --hidden 128" >> "$Q"
  echo "$S --tag s5_B2_1x128_sm_rate_bin --hidden 128 $RATE" >> "$Q"
done
for s in 1 2 3 4 5; do
  F="$COMMON --out $RES --seed $s --select-weights ema"
  echo "$F --split fold --val-fold $((s-1)) --hidden 96,96 --select-epoch 276 --tag final3A_G1_2x96_sm" >> "$Q"
  echo "$F --split all --epochs 276 --hidden 96,96 --select-epoch 276 --tag final3B_G1_2x96_sm_all" >> "$Q"
  echo "$F --split fold --val-fold $((s-1)) --hidden 128 $RATE --select-epoch 300 --tag final4A_G3_1x128_sm_rate" >> "$Q"
done
run_queue "$Q" 3
python3 experiments/shd_clean/cv_select.py "$SCR" | tee "$RUN_OUT/cv_selection_screen5.txt" || true
Q2=$RUN_OUT/queue_batch4_phase2.txt
python3 - "$RUN_OUT/cv_selection.json" "$Q2" "$COMMON --out $RES --select-weights ema --split fold --binary-input" "$RATE" <<'PY'
import json, sys
sel, q, common, rate = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cfg = json.load(open(sel))["configs"]
with open(q, "w") as f:
    for tag, extra in (("s5_B1_1x128_sm_bin", ""), ("s5_B2_1x128_sm_rate_bin", rate)):
        e = cfg[tag]["e_star"]
        name = tag.replace("s5_", "final4A_")
        for s in range(1, 6):
            f.write(f"{common} --seed {s} --val-fold {s-1} --hidden 128 {extra} --select-epoch {e} --tag {name}\n")
print(open(q).read())
PY
run_queue "$Q2" 3
finish batch4
