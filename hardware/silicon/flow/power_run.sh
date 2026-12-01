#!/usr/bin/env bash
# Gate-level power of esfa_core on real SHD test inferences:
#   1. stimulus + integer reference for N random test samples (fixed seed)
#   2. Verilator gate-level simulation of the netlist with VCD dump
#   3. OpenSTA report_power with the VCD activity (and SPEF if given)
#   4. combine with OpenRAM weight-SRAM energy (power_report.py)
# usage: power_run.sh <run_name> <netlist.v> <spef|none> <clk_ns> <n_samples> <full_check.json|none> [esfa_ref args]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
NAME=$1; NET=$2; SPEF=$3; CLK=$4; NS=$5; FULL=$6; shift 6
: "${SHD_TEST_H5:?set SHD_TEST_H5}"
OUT="$ESFA_RUNS/$NAME"; mkdir -p "$OUT"
PAR=${PAR:-4}
SRAM_LIB="${SRAM_LIB:-$ESFA_EDA/orfs/flow/platforms/sky130ram/sky130_sram_1rw1r_64x256_8/sky130_sram_1rw1r_64x256_8_TT_1p8V_25C.lib}"

"$PY" "$SIL_DIR/sim/esfa_ref.py" --shd "$SHD_TEST_H5" --out "$OUT/stim" --n-samples "$NS" --sample-seed 0 "$@" > "$OUT/ref_summary.json"
"$PY" "$SIL_DIR/sim/shard.py" split "$OUT/stim" "$NS"

vcd_dur() {  # duration in seconds of a VCD file (last timestamp x timescale)
  local ts unit last
  ts=$(grep -m1 -A1 '\$timescale' "$1" | tr '\n' ' ' | sed -E 's/.*\$timescale *([0-9]+) *([munpf]?s).*/\1 \2/')
  last=$(tail -c 2000000 "$1" | grep -a '^#' | tail -1 | tr -d '#')
  "$PY" -c "import sys; n,u=sys.argv[1].split(); m={'s':1,'ms':1e-3,'us':1e-6,'ns':1e-9,'ps':1e-12,'fs':1e-15}[u]; print(float(n)*m*int(sys.argv[2]))" "$ts" "$last"
}

for ((s0=0; s0<NS; s0+=PAR)); do
  ids=(); for ((s=s0; s<s0+PAR && s<NS; s++)); do ids+=($s); done
  bash "$FLOW_DIR/vl_gate_sim.sh" "$OUT/stim" "$NET" "$OUT" "$CLK" 1 "${ids[@]}"
  pids=()
  for s in "${ids[@]}"; do
    vcd_dur "$OUT/act_$s.vcd" > "$OUT/vcd_$s.dur"
    ( SPEF=$([ "$SPEF" = none ] && echo "" || echo "$SPEF") NET="$NET" VCD="$OUT/act_$s.vcd" \
      SCOPE=tb_esfa_core/dut RPT="$OUT/pwr_$s.rpt" CLK_PERIOD_NS=$CLK SIL_DIR="$SIL_DIR" SC_LIB="$SC_LIB" \
      "$STA" -no_init -exit "$FLOW_DIR/power_sky130.tcl" > "$OUT/sta_$s.log" 2>&1
      [ "${KEEP_VCD:-0}" = 1 ] || rm -f "$OUT/act_$s.vcd" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
done
FC=(); [ "$FULL" = none ] || FC=(--full-check "$FULL")
"$PY" "$SIL_DIR/sim/power_report.py" --gate-dir "$OUT" --stim "$OUT/stim" --clk-ns "$CLK" \
    --sram-lib "$SRAM_LIB" --label "$NAME" --out "$OUT/power_summary.json" "${FC[@]}"
