#!/usr/bin/env bash
# RTL conformance run: Python integer reference vs cycle-accurate RTL on real
# SHD test samples. Shards the sample list across CPU cores.
# usage: rtl_sim.sh <run_name> <n_samples|0=all> <n_shards> [extra esfa_ref.py args]
#   SIM=iverilog (default) or SIM=verilator; VARIANT=tb_rtl or tb_rtl_icg (clock-gated RAMs)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
NAME=$1; NS=$2; SHARDS=$3; shift 3
OUT="$ESFA_RUNS/$NAME"; mkdir -p "$OUT"
: "${SHD_TEST_H5:?set SHD_TEST_H5 to the shd_test.h5 path}"
SIM=${SIM:-iverilog}
VARIANT=${VARIANT:-tb_rtl}
DEFS=(); [ "$VARIANT" = tb_rtl_icg ] && DEFS=(-DESFA_ICG)
SRCS=("$SIL_DIR/rtl/esfa_ram.v" "$SIL_DIR/rtl/esfa_core.v" "$SIL_DIR/tb/tb_esfa_core.v")

"$PY" "$SIL_DIR/sim/esfa_ref.py" --shd "$SHD_TEST_H5" --out "$OUT/stim" --n-samples "$NS" "$@" | tee "$OUT/ref_summary.json"
"$PY" "$SIL_DIR/sim/shard.py" split "$OUT/stim" "$SHARDS"

if [ "$SIM" = verilator ]; then
  VERILATOR="${VERILATOR:-$ESFA_EDA/env_tools/bin/verilator}"
  "$VERILATOR" --binary --timing -O3 -j "$(nproc)" --top-module tb_esfa_core -Wno-fatal -Wno-lint -Wno-style \
      "${DEFS[@]}" --Mdir "$OUT/obj_$VARIANT" -MAKEFLAGS "CXX=g++ LINK=g++ AR=ar" "${SRCS[@]}" > "$OUT/verilator_build.log" 2>&1
  RUN=("$OUT/obj_$VARIANT/Vtb_esfa_core")
else
  "$IVERILOG" -g2012 "${DEFS[@]}" -o "$OUT/$VARIANT.vvp" -s tb_esfa_core "${SRCS[@]}"
  RUN=("$VVP" -n "$OUT/$VARIANT.vvp")
fi

pids=()
for ((s=0; s<SHARDS; s++)); do
  n=$(wc -l < "$OUT/stim/tokens_$s.hex")
  "${RUN[@]}" +wmem="$OUT/stim/wmem.hex" +tok="$OUT/stim/tokens_$s.hex" \
      +ntok="$n" +out="$OUT/rtl_$s.txt" > "$OUT/sim_$s.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" "$SIL_DIR/sim/shard.py" check "$OUT/stim" "$OUT" "$SHARDS"
