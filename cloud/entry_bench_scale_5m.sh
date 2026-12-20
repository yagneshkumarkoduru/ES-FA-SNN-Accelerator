#!/bin/bash
# 5M-neuron rung of the ladder pilot (needs more than the 24 GB of an L4). Root cause of the first
# attempt (run 20261202-115705): groups 571 did not divide 5714 filters; now 5712 filters, groups 714.
set -euo pipefail
BENCH_ARGS="--scales 2" bash /opt/run/code/cloud/entry_bench_scale.sh
