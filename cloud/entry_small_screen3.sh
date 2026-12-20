#!/bin/bash
# Screen 3 (validation only, --no-test): speaker-fold cross-validation.
# 6 configurations x 5 speaker folds (seed 300 + fold), strong augmentation,
# EMA 0.995, 300 epochs. Selection rule: experiments/shd_clean/cv_select.py and
# docs/CLEAN_PROTOCOL.md section 4.
#   F0 1x128 float (reference)        F1 1x128 QAT
#   F2 1x150 QAT                       F3 2x96 QAT
#   F4 1x128 QAT + rate penalty        F5 1x128 QAT + SE-adLIF-style readout loss
set -euo pipefail
cd /opt/run/code
. cloud/small_batch_lib.sh
setup_env
build_cache
BASE="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK --no-test --cuda-graph --epochs 300 --ema 0.995 --split fold --aug-ch-shift 4 --aug-time-stretch 0.2 --aug-drop-ch 0.1 --aug-drop-t 0.05"
Q=$RUN_OUT/queue_screen3.txt
: > "$Q"
# slowest configurations first so the tail of the queue is short
for f in 0 1 2 3 4; do echo "$BASE --val-fold $f --seed $((300+f)) --tag s3_F3_2x96_qat --hidden 96,96 --no-delays --qat" >> "$Q"; done
for f in 0 1 2 3 4; do
  S="$BASE --val-fold $f --seed $((300+f)) --no-delays"
  echo "$S --tag s3_F5_1x128_qat_smreadout --hidden 128 --qat --readout-loss softmax_sum" >> "$Q"
  echo "$S --tag s3_F2_1x150_qat --hidden 150 --qat" >> "$Q"
  echo "$S --tag s3_F1_1x128_qat --hidden 128 --qat" >> "$Q"
  echo "$S --tag s3_F4_1x128_qat_rate --hidden 128 --qat --rate-target 0.15 --rate-lambda 2.0" >> "$Q"
  echo "$S --tag s3_F0_1x128_float --hidden 128" >> "$Q"
done
run_queue "$Q" 3
finish screen3
python3 experiments/shd_clean/cv_select.py "$RES" | tee "$RUN_OUT/cv_selection.txt" || true
