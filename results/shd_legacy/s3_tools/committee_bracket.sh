#!/bin/bash
# Wait for top-3 to finish, then bracket the selection optimum.
cd /opt/shd

while pgrep -f committee_tta_eval_v17.py > /dev/null; do sleep 30; done

# Top-5: add 314 (next by eval acc)
python3 experiments/committee_tta_eval_v17.py \
  --run-dirs /opt/shd/committee \
  --members 271:ema,2026:ema,42:ema,123:ema,314:ema \
  --warps 0.95,1.0,1.05 --tta 8 --eval-repeats 3 --device auto \
  --data-dir /opt/shd/data \
  --out /opt/shd/committee/committee_top5.json \
  > /opt/shd/committee/eval_top5.log 2>&1
echo "top5 done"

# Top-2
python3 experiments/committee_tta_eval_v17.py \
  --run-dirs /opt/shd/committee \
  --members 271:ema,2026:ema \
  --warps 0.95,1.0,1.05 --tta 8 --eval-repeats 3 --device auto \
  --data-dir /opt/shd/data \
  --out /opt/shd/committee/committee_top2.json \
  > /opt/shd/committee/eval_top2.log 2>&1
echo "top2 done"

# Top-4 with extended warp grid
python3 experiments/committee_tta_eval_v17.py \
  --run-dirs /opt/shd/committee \
  --members 271:ema,2026:ema,42:ema,123:ema \
  --warps 0.9,0.95,1.0,1.05,1.1 --tta 8 --eval-repeats 3 --device auto \
  --data-dir /opt/shd/data \
  --out /opt/shd/committee/committee_top4_warpx.json \
  > /opt/shd/committee/eval_top4_warpx.log 2>&1
echo "top4 warpx done"
echo "ALL BRACKET TESTS DONE"
