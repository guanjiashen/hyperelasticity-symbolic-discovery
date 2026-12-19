#!/usr/bin/env bash
set -euo pipefail

root=/home/guanjs/hyper/simulation/nonproportional_strain_20261219
openradioss=/home/guanjs/OpenRadioss-latest-20251211
cd "$root"
for case_name in "$@"; do
  rm -rf "$case_name/run"
  mkdir -p "$case_name/run"
  cp "$case_name/${case_name}_0000.rad" "$case_name/${case_name}_0001.rad" core.meta "$case_name/run/"
  cp library/libraduser_sympy.so "$case_name/run/"
  (
    cd "$case_name/run"
    export OMP_NUM_THREADS=1 OMP_STACKSIZE=400m
    export RAD_CFG_PATH="$openradioss/hm_cfg_files"
    export LD_LIBRARY_PATH="$openradioss/extlib/hm_reader/linux64:${LD_LIBRARY_PATH:-}"
    "$openradioss/exec/starter_linux64_gf" -dylib libraduser_sympy.so -i "${case_name}_0000.rad" > starter_stdout.log 2>&1
    "$openradioss/exec/engine_linux64_gf" -dylib libraduser_sympy.so -i "${case_name}_0001.rad" > engine_stdout.log 2>&1
    echo "$case_name: normal termination"
  )
done
