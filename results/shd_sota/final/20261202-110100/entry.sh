#!/bin/bash
# Distilled students. Teachers fixed on validation: split = temperature-scaled validation-greedy
# 3-committee of the final pool; full = three full-train members with the R1 validation temperature.
set -euo pipefail
mkdir -p /opt/run/out/ckpt/f_r2 && aws s3 cp s3://esfa-shd-runs-969739653654/research/esfa-sota/20261202-073655-esfa-sota/out/ckpt/f_r2/seed_15.pt /opt/run/out/ckpt/f_r2/seed_15.pt --only-show-errors
mkdir -p /opt/run/out/ckpt/f_ssa && aws s3 cp s3://esfa-shd-runs-969739653654/research/esfa-sota/20261202-080717-esfa-sota/out/ckpt/f_ssa/seed_16.pt /opt/run/out/ckpt/f_ssa/seed_16.pt --only-show-errors
mkdir -p /opt/run/out/ckpt/f_r1 && aws s3 cp s3://esfa-shd-runs-969739653654/research/esfa-sota/20261202-074755-esfa-sota/out/ckpt/f_r1/seed_12.pt /opt/run/out/ckpt/f_r1/seed_12.pt --only-show-errors
JOBS=cloud/jobs/final_kd_split.tsv CONC=3 bash /opt/run/code/cloud/entry_sota_jobs.sh
