#!/usr/bin/env bash
# SKY130 HD: Yosys synthesis + OpenROAD place and route of esfa_core.
# usage: asic.sh <run_name> <clk_period_ns> [core_util=45] [icg=1]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
NAME=$1; PER=$2; UTIL=${3:-45}; ICG=${4:-1}
export OUT_DIR="$ESFA_RUNS/$NAME"; mkdir -p "$OUT_DIR"
export SIL_DIR SC_LIB PLAT ICG
export CLK_PERIOD_NS=$PER
export CLK_PERIOD_PS=$(awk "BEGIN{print int($PER*1000)}")
export CORE_UTIL=$UTIL

"$YOSYS" -q -l "$OUT_DIR/synth.log" -c "$FLOW_DIR/synth_sky130.ys.tcl"
grep -E "Chip area|Number of cells" "$OUT_DIR/synth_stat.txt" | tail -2
if [ "${SYNTH_ONLY:-0}" = 1 ]; then exit 0; fi
"$OPENROAD" -no_init -exit "$FLOW_DIR/pnr_sky130.tcl" > "$OUT_DIR/pnr.log" 2>&1 || { tail -30 "$OUT_DIR/pnr.log"; exit 1; }
grep -E "DIE_AREA|CORE_AREA" "$OUT_DIR/pnr.log"
cat "$OUT_DIR/final_wslack.rpt" "$OUT_DIR/final_area.rpt"
