#!/usr/bin/env bash
# Zero-delay functional gate-level simulation of a SKY130 netlist of
# esfa_core (post-synthesis or post-route) with the PDK cell models.
# Runs one shard per process; optionally dumps a VCD per shard for power.
# usage: gate_sim.sh <stim_dir> <netlist.v> <out_dir> <clk_ns> <vcd 0|1> <shard> [<shard> ...]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
STIM=$1; NET=$2; OUT=$3; CLK=$4; VCD=$5; shift 5
mkdir -p "$OUT"
if [ ! -f "$OUT/tb_gate.vvp" ] || [ "$NET" -nt "$OUT/tb_gate.vvp" ]; then
  "$IVERILOG" -g2012 -DGATE -DFUNCTIONAL -DUNIT_DELAY= -DCLK_PERIOD_NS=$CLK \
      -o "$OUT/tb_gate.vvp" -s tb_esfa_core \
      "$SC_DIR/verilog/primitives.v" "$SC_DIR/verilog/sky130_fd_sc_hd.v" \
      "$NET" "$SIL_DIR/tb/tb_esfa_core.v" 2> "$OUT/iverilog.log"
fi
pids=()
for s in "$@"; do
  n=$(wc -l < "$STIM/tokens_$s.hex")
  extra=()
  if [ "$VCD" = 1 ]; then extra+=(+vcd="$OUT/act_$s.vcd"); fi
  "$VVP" -n "$OUT/tb_gate.vvp" +wmem="$STIM/wmem.hex" +tok="$STIM/tokens_$s.hex" \
      +ntok="$n" +out="$OUT/gate_$s.txt" "${extra[@]}" > "$OUT/vvp_gate_$s.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
