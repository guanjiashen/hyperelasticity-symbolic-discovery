# Native CalculiX 2.23 material

The material module evaluates the isochoric energy, second Piola–Kirchhoff
stress and consistent tangent. The CalculiX adapter accepts Green–Lagrange
strain components in tensorial convention. Each `USER` material card supplies
two constants, a model ID and a bulk modulus in MPa. ID 1 selects the
two-term symbolic energy. IDs 2 and 3 select the fitted NN8 and NN4x2
models. The current manuscript build uses the [frozen PySR coefficients](pysr_primary.json)
and the quadratic volumetric energy `K*(J - 1)**2/2` for all three models.

## Build and link

Run these commands on Linux or WSL from the repository root. The build uses
GNU C and Fortran, OpenMP, SPOOLES, ARPACK, BLAS and LAPACK. On Ubuntu 24.04
the development packages are `build-essential`, `gfortran`, `patch`,
`libspooles-dev`, `libarpack2-dev`, `libblas-dev` and `liblapack-dev`.

Download the [official CalculiX 2.23 source archive](https://www.dhondt.de/ccx_2.23.src.tar.bz2).
Its SHA-256 is recorded in [sources.json](sources.json). Extract it into a
separate build directory and set `CCX_CORE` to its `ccx_2.23/src` directory.
`Makefile.local` reads the upstream file list.

```sh
REPO="$PWD"
CCX_CORE=/path/to/CalculiX/ccx_2.23/src
BUILD="$(mktemp -d)"

make -C "$CCX_CORE" -f "$REPO/src/calculix/Makefile.local" -j4 ccx_2.23_local
python3 src/calculix/generate_material.py --energy pysr --output "$BUILD/generated"
python3 src/calculix/link_native.py --core-dir "$CCX_CORE" \
  --sources "$BUILD/generated/invariant_models.f90" \
            "$BUILD/generated/material_kernel.f90" src/calculix/umat_user.f90 \
  --output "$BUILD/ccx_native"
```

Use both generated Fortran files together. The build records compiler commands
and SHA-256 hashes alongside the executable. It places the compiled user
routine before the upstream archive and leaves official source files intact.
The generator uses the public symbolic-expression parser and the archived
neural weights under `examples/neural_timing`. Solver material calls evaluate
compiled analytic derivatives.

The checked-in Fortran pair and the generator's `--energy laurent` default
support earlier examples using the Laurent energy and
`K*(J - 1 - log(J))`.

## Diagnostics

With the same link command and a fresh output path, add
`--instrumentation accepted_states` to enable double-precision accepted
displacement, velocity and acceleration output. This makes the reconstructed
dynamic grip force and numerical path postprocessing possible.
Add `--instrumentation newton_mapping` instead to build the local Newton
diagnostic. It also records accepted states. Use the plain native executable
when measuring structural run time.

The two patch files modify CalculiX 2.23
([© 1998–2025 Guido Dhondt](https://www.dhondt.de/)) and follow the
upstream GNU General Public License version 2. See [GPL-2.0.txt](GPL-2.0.txt).
These patches apply to the separately downloaded upstream source.
