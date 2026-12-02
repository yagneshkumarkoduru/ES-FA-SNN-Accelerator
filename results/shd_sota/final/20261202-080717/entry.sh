#!/bin/bash
set -euo pipefail
JOBS=cloud/jobs/final_pool_ssa.tsv CONC=3 bash /opt/run/code/cloud/entry_sota_jobs.sh
