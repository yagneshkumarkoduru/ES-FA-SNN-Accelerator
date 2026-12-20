#!/bin/bash
cd /opt/shd
nohup python3 experiments/committee_tta_eval_v17.py \
  --run-dirs /opt/shd/committee \
  --members 42:ema,123:ema,999:ema,777:ema,2026:ema,314:ema,271:ema \
  --warps 0.95,1.0,1.05 \
  --tta 8 \
  --eval-repeats 3 \
  --device auto \
  --data-dir /opt/shd/data \
  --out /opt/shd/committee/committee_report.json \
  > /opt/shd/committee/eval.log 2>&1 &
echo "eval started pid $!"
