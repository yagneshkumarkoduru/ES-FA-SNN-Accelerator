#!/bin/bash
DEVICE="$1"
THREADS="$2"
NEURON="${3:-rsfa}"
cd /opt/shd || exit 1

if [ "$DEVICE" = "cuda" ]; then
  HIDDEN=1024
else
  HIDDEN=512
fi

python3 -u experiments/benchmark_shd_v18.py \
  --neuron "$NEURON" \
  --hidden "$HIDDEN" --layers 3 --batch-size 64 --epochs 400 --seeds 42 \
  --lr 1e-2 --lr-min 1e-5 --eps 1e-5 --warmup-epochs 10 --ema-decay 0.999 \
  --weight-decay 1e-2 --label-smoothing 0.1 --grad-clip 1.0 --heterogeneous \
  --train-drop --warp --tta 8 --tta-drop-time 0.05 --tta-drop-neuron 0.03 \
  --val-fraction 0.05 --split-seed 20260919 \
  --checkpoint-every 10 \
  --device "$DEVICE" --threads "$THREADS" \
  --data-dir ./data \
  --output-dir results/shd_v19_${NEURON}
