#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
openradioss="${OPENRADIOSS_ROOT:?Set OPENRADIOSS_ROOT to the OpenRadioss source/build tree}"
openradioss="$(cd "$openradioss" && pwd)"
output="${STRAIN_WORK:-$root/../../build/nonproportional_strain}"
mkdir -p "$output"
output="$(cd "$output" && pwd)"
cd "$root"
if (( $# == 0 )); then set -- moderate strong; fi
for case_name in "$@"; do
  case "$case_name" in moderate|strong) ;; *) echo "Use moderate or strong" >&2; exit 2 ;; esac
  target="$output/$case_name"
  mkdir "$target"
  mkdir "$target/run"
  cp "$case_name/reference.json" "$target/"
  cp "$case_name/${case_name}_0000.rad" "$case_name/${case_name}_0001.rad" core.meta "$target/run/"
  cp library/libraduser_sympy.so "$target/run/"
  (
    cd "$target/run"
    export OMP_NUM_THREADS=1 OMP_STACKSIZE=400m
    export RAD_CFG_PATH="$openradioss/hm_cfg_files"
    export LD_LIBRARY_PATH="$openradioss/extlib/hm_reader/linux64:${LD_LIBRARY_PATH:-}"
    "$openradioss/exec/starter_linux64_gf" -dylib libraduser_sympy.so -i "${case_name}_0000.rad" > starter_stdout.log 2>&1
    "$openradioss/exec/engine_linux64_gf" -dylib libraduser_sympy.so -i "${case_name}_0001.rad" > engine_stdout.log 2>&1
    echo "$case_name: normal termination"
  )
done
