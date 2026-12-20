#!/bin/bash
# Wait for the main eval to finish, then run selected-subset committees sequentially.
cd /opt/shd

# Wait for the current eval process to exit
while pgrep -f committee_tta_eval_v17.py > /dev/null; do sleep 30; done

# Top-4 by measured EMA accuracy: 271, 2026, 42, 123
python3 experiments/committee_tta_eval_v17.py \
  --run-dirs /opt/shd/committee \
  --members 271:ema,2026:ema,42:ema,123:ema \
  --warps 0.95,1.0,1.05 \
  --tta 8 \
  --eval-repeats 3 \
  --device auto \
  --data-dir /opt/shd/data \
  --out /opt/shd/committee/committee_top4.json \
  > /opt/shd/committee/eval_top4.log 2>&1
echo "top4 done"

# Top-3 by measured EMA accuracy: 271, 2026, 42
python3 experiments/committee_tta_eval_v17.py \
  --run-dirs /opt/shd/committee \
  --members 271:ema,2026:ema,42:ema \
  --warps 0.95,1.0,1.05 \
  --tta 8 \
  --eval-repeats 3 \
  --device auto \
  --data-dir /opt/shd/data \
  --out /opt/shd/committee/committee_top3.json \
  > /opt/shd/committee/eval_top3.log 2>&1
echo "top3 done"
echo "ALL SELECTION TESTS DONE"
