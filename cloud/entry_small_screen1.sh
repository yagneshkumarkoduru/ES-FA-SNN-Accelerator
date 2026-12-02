#!/bin/bash
# Screen 1 (validation only, --no-test): architecture under 50k parameters.
# 5 architectures x 2 screening seeds (101, 102), 300 epochs, shared base recipe.
set -euo pipefail
cd /opt/run/code
. cloud/small_batch_lib.sh
setup_env
build_cache
BASE="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK --no-test --cuda-graph --epochs 300 --ema 0.995 --aug-ch-shift 2 --aug-time-stretch 0.1 --aug-drop-ch 0.05"
Q=$RUN_OUT/queue_screen1.txt
: > "$Q"
for s in 101 102; do
  echo "$BASE --seed $s --tag s1_B_1x112_delay --hidden 112" >> "$Q"
  echo "$BASE --seed $s --tag s1_D_2x72_delay --hidden 72,72" >> "$Q"
  echo "$BASE --seed $s --tag s1_A_1x128 --hidden 128 --no-delays" >> "$Q"
  echo "$BASE --seed $s --tag s1_C_2x96 --hidden 96,96 --no-delays" >> "$Q"
  echo "$BASE --seed $s --tag s1_E_1x150 --hidden 150 --no-delays" >> "$Q"
done
run_queue "$Q" 3
finish screen1
