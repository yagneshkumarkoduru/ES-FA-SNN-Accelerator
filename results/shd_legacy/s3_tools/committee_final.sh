#!/bin/bash
set -e
cd /opt/shd

# Seed 5 EMA (completed run)
aws s3 cp s3://esfa-shd-runs-969739653654/shd/20261004-205827/shd_results.zip committee/seed5.zip --no-progress --quiet
unzip -o -j committee/seed5.zip 'results/*/seed_5_ema.pt' -d committee >/dev/null

# Seed 11 partial EMA (watchdog-stopped run; EMA lives in the last checkpoint)
aws s3 cp s3://esfa-shd-runs-969739653654/shd/20261004-205850/shd_results_latest.zip committee/seed11.zip --no-progress --quiet
unzip -o -j committee/seed11.zip 'results/*/seed_11.ckpt.pt' -d committee >/dev/null
python3 - <<'EOF'
import torch
ck = torch.load('/opt/shd/committee/seed_11.ckpt.pt', map_location='cpu')
torch.save(ck['ema'], '/opt/shd/committee/seed_11_ema.pt')
print('seed 11 ema extracted, epoch', ck.get('epoch'))
EOF

ls -la committee/seed_5_ema.pt committee/seed_11_ema.pt

# Final config A: new top-4 (271, 5, 2026, 42), extended warp, 5 draws
python3 experiments/committee_tta_eval_v17.py --run-dirs /opt/shd/committee \
  --members 271:ema,5:ema,2026:ema,42:ema \
  --warps 0.9,0.95,1.0,1.05,1.1 --tta 8 --eval-repeats 5 --device auto \
  --data-dir /opt/shd/data --out /opt/shd/committee/final_top4x.json > final_top4x.log 2>&1
echo "A done"

# Final config B: new top-3 (271, 5, 2026), extended warp, 5 draws
python3 experiments/committee_tta_eval_v17.py --run-dirs /opt/shd/committee \
  --members 271:ema,5:ema,2026:ema \
  --warps 0.9,0.95,1.0,1.05,1.1 --tta 8 --eval-repeats 5 --device auto \
  --data-dir /opt/shd/data --out /opt/shd/committee/final_top3x.json > final_top3x.log 2>&1
echo "B done"
echo "FINAL EVALS DONE"
