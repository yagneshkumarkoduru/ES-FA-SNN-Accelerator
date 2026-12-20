#!/bin/bash
cd /opt/shd/committee
for f in committee_report.json committee_top4.json committee_top3.json committee_top5.json committee_top2.json committee_top4_warpx.json; do
  aws s3 cp "$f" "s3://esfa-shd-runs-969739653654/shd/committee_reports/$f" --no-progress --quiet && echo "uploaded $f"
done
echo "ARCHIVE DONE"
