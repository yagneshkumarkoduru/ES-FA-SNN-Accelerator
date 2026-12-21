#!/usr/bin/env bash
# iCE40UP5K fit: Yosys synth_ice40 + nextpnr-ice40 (SG48 package) + icepack.
# Runs with the YosysHQ OSS CAD Suite (Windows Git Bash or Linux).
# usage: ice40.sh <out_dir> [freq_mhz=24] [seeds="1 2 3"]   (env ADAPT=1: trained-model core; LANES=4 or 8)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIL="$(cd "$HERE/.." && pwd)"
OSS="${OSS_CAD:-/c/oss-cad-suite}"
BIN="$OSS/bin"
export PATH="$OSS/bin:$OSS/lib:$PATH"
OUT=$1; FREQ=${2:-24}; SEEDS=${3:-"1 2 3"}; ADAPT=${ADAPT:-0}
mkdir -p "$OUT"
cd "$SIL"
OUTW="$OUT"; if command -v cygpath >/dev/null; then OUTW=$(cygpath -m "$OUT"); fi
"$BIN/yosys" -q -l "$OUT/yosys_ice40.log" -p "read_verilog rtl/esfa_ram.v rtl/esfa_core.v rtl/esfa_top_ice40.v; chparam -set ADAPT $ADAPT -set P ${LANES:-8} esfa_top_ice40; synth_ice40 -top esfa_top_ice40 -dsp -json $OUTW/esfa_ice40.json; tee -o $OUTW/yosys_ice40_stat.txt stat"
for s in $SEEDS; do
  "$BIN/nextpnr-ice40" --up5k --package sg48 --json "$OUT/esfa_ice40.json" --asc "$OUT/esfa_ice40_s$s.asc" \
      --freq "$FREQ" --seed "$s" --pcf-allow-unconstrained --report "$OUT/nextpnr_report_s$s.json" \
      -l "$OUT/nextpnr_s$s.log" -q || true
done
"$BIN/yosys" -V > "$OUT/tool_versions.txt"
"$BIN/nextpnr-ice40" --version >> "$OUT/tool_versions.txt" 2>&1 || true
