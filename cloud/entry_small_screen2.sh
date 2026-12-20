#!/bin/bash
# Screen 2 (validation only, --no-test): regularisation recipe.
# Screen 1 logs showed train 96% vs speaker-disjoint val 74-83% by epoch 30,
# so this screen varies dropout, augmentation strength and label smoothing on
# the two leading 1-layer candidates (1x128 no delays, 1x112 with delays),
# 4 recipes x 2 archs x 2 screening seeds (101, 102), 300 epochs.
set -euo pipefail
cd /opt/run/code
. cloud/small_batch_lib.sh
setup_env
build_cache
BASE="python3 experiments/shd_clean/train.py --data-dir $RUN_DATA --cache-dir $CACHE --out $RES --ckpt-dir $CK --no-test --cuda-graph --epochs 300 --ema 0.995"
AUG1="--aug-ch-shift 2 --aug-time-stretch 0.1 --aug-drop-ch 0.05"
AUG2="--aug-ch-shift 4 --aug-time-stretch 0.2 --aug-drop-ch 0.1 --aug-drop-t 0.05"
Q=$RUN_OUT/queue_screen2.txt
: > "$Q"
for s in 101 102; do
  for a in "B_1x112_delay|--hidden 112" "A_1x128|--hidden 128 --no-delays"; do
    tag=${a%%|*}; arch=${a#*|}
    echo "$BASE --seed $s $arch --tag s2_${tag}_R1_do2 $AUG1 --dropout 0.2" >> "$Q"
    echo "$BASE --seed $s $arch --tag s2_${tag}_R2_augS $AUG2" >> "$Q"
    echo "$BASE --seed $s $arch --tag s2_${tag}_R3_augS_do2 $AUG2 --dropout 0.2" >> "$Q"
    echo "$BASE --seed $s $arch --tag s2_${tag}_R4_augS_do2_ls $AUG2 --dropout 0.2 --label-smoothing 0.1" >> "$Q"
  done
done
run_queue "$Q" 3
finish screen2
