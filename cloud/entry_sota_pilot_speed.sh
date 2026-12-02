#!/bin/bash
# Speed-only pilot (no learning runs) for a second instance type.
set -euo pipefail
PILOT_LEARN=0 bash /opt/run/code/cloud/entry_sota_pilot.sh
