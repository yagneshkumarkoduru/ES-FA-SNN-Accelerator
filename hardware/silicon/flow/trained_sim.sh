#!/usr/bin/env bash
# Run a TRAINED integer SHD model (experiments/shd_clean export) on the ADAPT = 1
# core in cycle-accurate RTL simulation and check it bit for bit against the
# integer reference (class and all 20 readout scores per test input).
# usage: trained_sim.sh <run_name> <export.json> <n_shards> [n_samples=0 (all)]
#   SIM=verilator (default) or SIM=iverilog; LANES=8 (default) or 4; BINARY=1 for --binary-input models
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
NAME=$1; EXPORT=$2; SHARDS=$3; NS=${4:-0}
OUT="$ESFA_RUNS/$NAME"; mkdir -p "$OUT"
: "${SHD_TEST_H5:?set SHD_TEST_H5 to the shd_test.h5 path}"
SIM=${SIM:-verilator}
SRCS=("$SIL_DIR/rtl/esfa_ram.v" "$SIL_DIR/rtl/esfa_core.v" "$SIL_DIR/tb/tb_esfa_core.v")
LANES=${LANES:-8}
PARAMS=(-GADAPT=1 -GMAXTOK=4000000 -GP=$LANES)
OBJ="$ESFA_RUNS/obj_trained_p$LANES"

"$PY" "$SIL_DIR/sim/trained_ref.py" --export "$EXPORT" --shd "$SHD_TEST_H5" --out "$OUT/stim" --n "$NS" --lanes "$LANES" ${BINARY:+--binary} | tee "$OUT/ref_summary.json"
"$PY" "$SIL_DIR/sim/shard.py" split "$OUT/stim" "$SHARDS"

if [ "$SIM" = verilator ]; then
  VERILATOR="${VERILATOR:-$ESFA_EDA/env_tools/bin/verilator}"
  if [ ! -x "$OBJ/Vtb_esfa_core" ] || [ "$SIL_DIR/rtl/esfa_core.v" -nt "$OBJ/Vtb_esfa_core" ] \
     || [ "$SIL_DIR/tb/tb_esfa_core.v" -nt "$OBJ/Vtb_esfa_core" ]; then
    "$VERILATOR" --binary --timing -O3 -j "$(nproc)" --top-module tb_esfa_core -Wno-fatal -Wno-lint -Wno-style \
        "${PARAMS[@]}" --Mdir "$OBJ" -MAKEFLAGS "CXX=g++ LINK=g++ AR=ar" "${SRCS[@]}" \
        > "$OUT/verilator_build.log" 2>&1
  fi
  RUN=("$OBJ/Vtb_esfa_core")
else
  "$IVERILOG" -g2012 -P tb_esfa_core.ADAPT=1 -P tb_esfa_core.MAXTOK=4000000 -P tb_esfa_core.P=$LANES -o "$OUT/tb.vvp" -s tb_esfa_core "${SRCS[@]}"
  RUN=("$VVP" -n "$OUT/tb.vvp")
fi

pids=()
for ((s=0; s<SHARDS; s++)); do
  n=$(wc -l < "$OUT/stim/tokens_$s.hex")
  "${RUN[@]}" +wmem="$OUT/stim/wmem.hex" +prm="$OUT/stim/params.hex" +ko="$OUT/stim/ko.hex" \
      +tok="$OUT/stim/tokens_$s.hex" +ntok="$n" +out="$OUT/rtl_$s.txt" > "$OUT/sim_$s.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" "$SIL_DIR/sim/shard.py" check "$OUT/stim" "$OUT" "$SHARDS" | tee "$OUT/check_summary.txt"
