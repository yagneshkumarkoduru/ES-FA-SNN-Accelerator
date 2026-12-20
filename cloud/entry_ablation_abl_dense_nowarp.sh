#!/bin/bash
# Place-tied delay layer ablation (docs/SOTA_PUSH.md section 5); seeds 11-16 pair with f_r1.
set -euo pipefail
JOBS=cloud/jobs/ablation_abl_dense_nowarp.tsv CONC=3 bash /opt/run/code/cloud/entry_sota_jobs.sh
