#!/usr/bin/env bash
set -euo pipefail
# The calculation used the LS-DYNA SMP double-precision R11.2.0 executable
# with one CPU thread. Set any site-specific ANSYS/LSTC licensing variables
# in the shell before invoking this script.
lsdyna_dp.e i=mat127_single_element.k ncpu=1
