#!/usr/bin/env bash
# Build Verilator-friendly functional models of every SKY130 HD cell used by
# a netlist: combinational/sequential functions are taken from the liberty
# file (Yosys read_liberty), the ICG from cells_extra.v, and physical-only
# cells (tap, fill, decap) become empty modules.
# usage: make_cells.sh <netlist.v> <out_cells.v>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
NET=$1; OUTV=$2
TMP=$(mktemp -d)
"$YOSYS" -q -p "read_liberty -ignore_miss_func $SC_LIB; write_verilog -noattr $TMP/gen.v"
"$PY" - "$NET" "$TMP/gen.v" "$FLOW_DIR/cells_extra.v" "$OUTV" <<'EOF'
import re, sys
net, gen, extra, out = sys.argv[1:5]
used = set(re.findall(r"^\s*(sky130_fd_sc_hd__\w+)\s", open(net).read(), re.M))
src = open(gen).read()
mods = {m.group(1): m.group(0) for m in re.finditer(r"module (sky130_fd_sc_hd__\w+)\(.*?endmodule", src, re.S)}
ex = open(extra).read()
exmods = set(re.findall(r"module (sky130_fd_sc_hd__\w+)", ex))
parts = [ex]
for c in sorted(used):
    if c in exmods:
        continue
    if c in mods and ("output" in mods[c]):
        parts.append(mods[c])
    else:
        parts.append(f"module {c}();\nendmodule\n")
        print("stub", c)
open(out, "w").write("\n".join(parts))
print("cells", len(used))
EOF
rm -rf "$TMP"
