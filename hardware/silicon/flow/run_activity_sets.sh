#!/usr/bin/env bash
# Full-test-set RTL conformance for the three random-weight activity levels
# (scales calibrated on SHD train samples by sim/calibrate.py, weight seed 1).
# usage: run_activity_sets.sh <n_shards> [n_samples=0 (all)]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SH=$1; NS=${2:-0}
export SIM=${SIM:-verilator} VARIANT=${VARIANT:-tb_rtl_icg}
declare -A SIN=( [r02]=2.279 [r05]=4.382 [r10]=8.108 )
declare -A SREC=( [r02]=1.139 [r05]=2.191 [r10]=4.054 )
for a in r05 r02 r10; do
  bash "$HERE/rtl_sim.sh" "full_$a" "$NS" "$SH" --weight-seed 1 \
      --scale-in "${SIN[$a]}" --scale-rec "${SREC[$a]}" --scale-out 16
done
