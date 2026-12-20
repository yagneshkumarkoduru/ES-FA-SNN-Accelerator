#!/bin/bash
cd /opt/shd/committee
aws s3 cp final_top4x.json s3://esfa-shd-runs-969739653654/shd/committee_reports/final_top4x.json --no-progress --quiet && echo "uploaded final_top4x"
aws s3 cp /opt/shd/final_top4x.log s3://esfa-shd-runs-969739653654/shd/committee_reports/final_top4x.log --no-progress --quiet && echo "uploaded final_top4x log"
sleep 300
aws s3 cp final_top3x.json s3://esfa-shd-runs-969739653654/shd/committee_reports/final_top3x.json --no-progress --quiet || true
aws s3 cp /opt/shd/final_top3x.log s3://esfa-shd-runs-969739653654/shd/committee_reports/final_top3x.log --no-progress --quiet || true
echo "ARCHIVE2 DONE"
