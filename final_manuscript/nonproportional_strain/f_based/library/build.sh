#!/usr/bin/env bash
set -euo pipefail
ROOT="${OPENRADIOSS_ROOT:?Set OPENRADIOSS_ROOT to the OpenRadioss source/build tree}"
export RAD_USERLIB_SDK_PATH="$ROOT/tools/userlib/userlib_sdk/userlib_sdk"
export RAD_USERLIB_ARCH="linux64_gfortran"
cd "$(dirname "${BASH_SOURCE[0]}")"
"$RAD_USERLIB_SDK_PATH/$RAD_USERLIB_ARCH/build_userlib.bash" \
  starter="lecmuser01.f90" engine="luser01.f90" outfile="libraduser_sympy.so" -free
test -s libraduser_sympy.so
