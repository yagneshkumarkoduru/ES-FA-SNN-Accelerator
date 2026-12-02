#!/bin/bash
# Distilled students. Teachers fixed on validation: split = temperature-scaled validation-greedy
# 3-committee of the final pool; full = three full-train members with the R1 validation temperature.
set -euo pipefail
mkdir -p /opt/run/out/ckpt/f_full && aws s3 cp s3://esfa-shd-runs-969739653654/research/esfa-sota/20261202-074658-esfa-sota/out/ckpt/f_full/seed_31.pt /opt/run/out/ckpt/f_full/seed_31.pt --only-show-errors
mkdir -p /opt/run/out/ckpt/f_full && aws s3 cp s3://esfa-shd-runs-969739653654/research/esfa-sota/20261202-074658-esfa-sota/out/ckpt/f_full/seed_32.pt /opt/run/out/ckpt/f_full/seed_32.pt --only-show-errors
mkdir -p /opt/run/out/ckpt/f_full && aws s3 cp s3://esfa-shd-runs-969739653654/research/esfa-sota/20261202-074658-esfa-sota/out/ckpt/f_full/seed_33.pt /opt/run/out/ckpt/f_full/seed_33.pt --only-show-errors
JOBS=cloud/jobs/final_kd_full.tsv CONC=3 bash /opt/run/code/cloud/entry_sota_jobs.sh
