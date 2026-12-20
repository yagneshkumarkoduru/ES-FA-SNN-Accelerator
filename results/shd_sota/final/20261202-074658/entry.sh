#!/bin/bash
set -euo pipefail
JOBS=cloud/jobs/final_full_a.tsv CONC=4 bash /opt/run/code/cloud/entry_sota_jobs.sh
