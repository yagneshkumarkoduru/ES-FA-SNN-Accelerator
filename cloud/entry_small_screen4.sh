#!/bin/bash
# Screen 4 (validation only, --no-test): speaker-fold CV of the combinations.
# All configs: QAT, softmax-sum readout loss, strong augmentation, EMA 0.995,
# 300 epochs, folds 0-4 with seeds 300 + fold (same as screen 3).
#   G1 2x96   G2 1x150   G3 1x128 + rate   G4 2x96 + rate   G5 1x150 + rate
#   G6 1x128 with an 18-bit state (wrap-around check against screen 3 F5)
set -euo pipefail
cd /opt/run/code
. cloud/small_batch_lib.sh
setup_env
build_cache
BASE="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK --no-test --cuda-graph --epochs 300 --ema 0.995 --split fold --aug-ch-shift 4 --aug-time-stretch 0.2 --aug-drop-ch 0.1 --aug-drop-t 0.05 --no-delays --qat --readout-loss softmax_sum"
RATE="--rate-target 0.15 --rate-lambda 2.0"
Q=$RUN_OUT/queue_screen4.txt
: > "$Q"
for f in 0 1 2 3 4; do
  S="$BASE --val-fold $f --seed $((300+f))"
  echo "$S --tag s4_G1_2x96_sm --hidden 96,96" >> "$Q"
  echo "$S --tag s4_G4_2x96_sm_rate --hidden 96,96 $RATE" >> "$Q"
done
for f in 0 1 2 3 4; do
  S="$BASE --val-fold $f --seed $((300+f))"
  echo "$S --tag s4_G2_1x150_sm --hidden 150" >> "$Q"
  echo "$S --tag s4_G5_1x150_sm_rate --hidden 150 $RATE" >> "$Q"
  echo "$S --tag s4_G3_1x128_sm_rate --hidden 128 $RATE" >> "$Q"
  echo "$S --tag s4_G6_1x128_sm_18bit --hidden 128 --state-bits 18" >> "$Q"
done
run_queue "$Q" 3
finish screen4
python3 experiments/shd_clean/cv_select.py "$RES" | tee "$RUN_OUT/cv_selection.txt" || true
