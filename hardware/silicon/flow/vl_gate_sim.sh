#!/usr/bin/env bash
# Verilator (2-state, zero-delay) simulation of a SKY130 gate-level netlist of
# esfa_core with liberty-derived cell models. Much faster than event-driven
# simulation with the PDK UDP models; functional equivalence is checked
# bit-exactly against the Python reference on every sample, and spot-checked
# against the PDK-model Icarus run (gate_sim.sh).
# usage: vl_gate_sim.sh <stim_dir> <netlist.v> <out_dir> <clk_ns> <vcd 0|1> <shard> [<shard> ...]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
STIM=$1; NET=$2; OUT=$3; CLK=$4; VCD=$5; shift 5
VERILATOR="${VERILATOR:-$ESFA_EDA/env_tools/bin/verilator}"
mkdir -p "$OUT"
BIN="$OUT/obj_t$VCD/Vtb_esfa_core"
if [ ! -x "$BIN" ] || [ "$NET" -nt "$BIN" ] || [ "$SIL_DIR/tb/tb_esfa_core.v" -nt "$BIN" ]; then
  bash "$FLOW_DIR/make_cells.sh" "$NET" "$OUT/cells_vl.v" > "$OUT/make_cells.log"
  trace=()
  if [ "$VCD" = 1 ]; then trace=(--trace --trace-underscore --trace-depth 2 --trace-max-array 4096 --trace-max-width 4096); fi
  "$VERILATOR" --binary --timing -O3 -j "$(nproc)" --top-module tb_esfa_core \
      -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN -Wno-UNOPTFLAT \
      -DGATE -DCLK_PERIOD_NS=$CLK "${trace[@]}" \
      --Mdir "$OUT/obj_t$VCD" -MAKEFLAGS "CXX=g++ LINK=g++ AR=ar" \
      "$OUT/cells_vl.v" "$NET" "$SIL_DIR/tb/tb_esfa_core.v" > "$OUT/verilator_build_t$VCD.log" 2>&1
fi
pids=()
for s in "$@"; do
  n=$(wc -l < "$STIM/tokens_$s.hex")
  extra=()
  if [ "$VCD" = 1 ]; then extra+=(+vcd="$OUT/act_$s.vcd"); fi
  "$BIN" +wmem="$STIM/wmem.hex" +tok="$STIM/tokens_$s.hex" +ntok="$n" \
      +out="$OUT/gate_$s.txt" "${extra[@]}" > "$OUT/vl_$s.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
