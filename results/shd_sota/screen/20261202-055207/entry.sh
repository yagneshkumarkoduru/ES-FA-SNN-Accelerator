#!/bin/bash
set -euo pipefail
CACHES='10:5 10:2 5:5' JOBS=cloud/jobs/screen12_e.tsv CONC=3 bash /opt/run/code/cloud/entry_sota_jobs.sh
