#!/bin/bash
# Final 2: 5 seeds of the configuration chosen by speaker-fold cross-validation
# (results/shd_clean_small/screen3/cv_selection.json): s3_F5_1x128_qat_smreadout,
# 1 x 128 recurrent ShiftAdapt neurons, no delays, 37,396 parameters, QAT
# (integer-exact deployment), SE-adLIF-style readout loss, strong augmentation,
# EMA 0.995, 300 epochs. Checkpoint rule fixed by CV: EMA weights of epoch
# E* = 293 (no per-run selection). Seed s holds out speaker fold s - 1. Test is
# evaluated once per seed at the end. Protocol: docs/CLEAN_PROTOCOL.md section 4.
set -euo pipefail
cd /opt/run/code
. cloud/small_batch_lib.sh
setup_env
build_cache
BASE="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK --cuda-graph --epochs 300 --ema 0.995 --split fold --aug-ch-shift 4 --aug-time-stretch 0.2 --aug-drop-ch 0.1 --aug-drop-t 0.05"
Q=$RUN_OUT/queue_final2.txt
: > "$Q"
for s in 1 2 3 4 5; do
  echo "$BASE --seed $s --val-fold $((s-1)) --hidden 128 --no-delays --qat --readout-loss softmax_sum --select-epoch 293 --select-weights ema --tag final2_F5_1x128_qat_smreadout" >> "$Q"
done
run_queue "$Q" 3
finish final2
