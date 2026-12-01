# Tool environment for the ES-FA silicon flow (run under WSL2 Ubuntu / Linux).
# All locations can be overridden from the environment; nothing here needs root.
#   ESFA_EDA     user-space tool prefix (micromamba envs, volare PDK, ORFS checkout)
#   ESFA_RUNS    scratch directory for generated netlists, layouts, VCDs
#   SHD_TEST_H5  path to the official SHD test set (shd_test.h5), required
FLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIL_DIR="$(cd "$FLOW_DIR/.." && pwd)"
REPO_DIR="$(cd "$SIL_DIR/../.." && pwd)"

export ESFA_EDA="${ESFA_EDA:-$HOME/esfa_eda}"
export ESFA_RUNS="${ESFA_RUNS:-$HOME/esfa_runs}"
export YOSYS="${YOSYS:-$ESFA_EDA/env_tools/bin/yosys}"
export IVERILOG="${IVERILOG:-$ESFA_EDA/env_tools/bin/iverilog}"
export VVP="${VVP:-$ESFA_EDA/env_tools/bin/vvp}"
export OPENROAD="${OPENROAD:-$ESFA_EDA/env_or/bin/openroad}"
export STA="${STA:-$HOME/opensta-src/build/sta}"
export PY="${PY:-$ESFA_EDA/venv/bin/python}"
export PDK_ROOT="${PDK_ROOT:-$ESFA_EDA/pdk}"
export SC_DIR="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd"
export SC_LIB="$SC_DIR/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
export SRAM_DIR="$PDK_ROOT/sky130A/libs.ref/sky130_sram_macros"
export PLAT="${PLAT:-$ESFA_EDA/orfs/flow/platforms/sky130hd}"
mkdir -p "$ESFA_RUNS"
