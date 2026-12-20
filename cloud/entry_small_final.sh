#!/bin/bash
# Final 5-seed run of the small clean-protocol model chosen on validation:
# screen 2 config s2_A_1x128_R2_augS (highest mean val_acc_selected, 86.28 +/- 1.05
# over screening seeds 101/102; results/shd_clean_small/screen2/aggregate.txt).
# 1 layer x 128 recurrent ShiftAdapt neurons, no delays, 37,396 parameters,
# strong augmentation, EMA 0.995, 300 epochs. Seeds 1-5 (disjoint from the
# screening seeds). Checkpoint chosen on speaker-disjoint validation inside each
# run; the test file is evaluated exactly once per seed, at the end.
set -euo pipefail
cd /opt/run/code
. cloud/small_batch_lib.sh
setup_env
build_cache
BASE="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK --cuda-graph --epochs 300 --ema 0.995"
AUG2="--aug-ch-shift 4 --aug-time-stretch 0.2 --aug-drop-ch 0.1 --aug-drop-t 0.05"
Q=$RUN_OUT/queue_final.txt
: > "$Q"
for s in 1 2 3 4 5; do
  echo "$BASE --seed $s --hidden 128 --no-delays --tag final_A_1x128_augS $AUG2" >> "$Q"
done
run_queue "$Q" 3
finish final
