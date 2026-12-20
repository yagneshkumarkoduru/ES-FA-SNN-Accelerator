#!/bin/bash
set -e
cd /opt/shd
mkdir -p committee

# Committee evaluator (with CUDA support)
aws s3 cp s3://esfa-shd-runs-969739653654/tools/committee_tta_eval_v17.py \
  experiments/committee_tta_eval_v17.py --no-progress --quiet

# Fetch all seven member EMA states from their run result zips
for rid in 20260924-185307 20261001-181945 20261001-182007 20261002-084558 20261002-084701 20261002-084746 20261002-084838; do
  aws s3 cp "s3://esfa-shd-runs-969739653654/shd/${rid}/shd_results.zip" "committee/${rid}.zip" --no-progress --quiet
  unzip -o -j "committee/${rid}.zip" 'results/*/seed_*_ema.pt' -d committee >/dev/null
done

ls -la committee/*.pt
echo "SETUP DONE"
