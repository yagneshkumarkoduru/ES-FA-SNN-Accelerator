#!/bin/bash
# Distilled students: teachers = 3-member validation-greedy committee of the final pool (DA-SNN and SSA seeds).
set -euo pipefail
export POOL_FROM="20261202-074755-esfa-sota 20261202-073630-esfa-sota 20261202-073655-esfa-sota 20261202-080717-esfa-sota" POOL_TAGS="f_r1 f_r2 f_r3 f_ssa" KD_K=3 KD_JOBS=cloud/jobs/final_kd.tsv CONC=3
bash /opt/run/code/cloud/entry_sota_final.sh
