# Hyperelasticity Symbolic Discovery

Source and data for neural-surrogate-assisted discovery of compact
hyperelastic strain-energy laws and deployment in OpenRadioss.

This initial publication preserves selected discovery sources, numerical
datasets and frozen results. The workflows retain some historical paths and
are not yet certified as a fully portable, end-to-end reproducibility release.

## Contents

- `src`: neural training, symbolic regression and pruning in `nn_invariant`,
  plus the OpenRadioss exporter, SymPy code generator and USER01 library in
  `openradioss`.
- `data`: experimental inputs and provenance, with frozen plotting tables
  under `figure_data`.
- `examples`: perforated-plate and Meunier ball-impact inputs, meshes and
  results, plus the single-thread audit under `material_point`.
  The archived Meunier network and original five-term symbolic package are
  stored in `examples/figure10_cann_csr/nn_cache/output`. The newer two-term
  energy and general-function code-generation examples are in
  `examples/sympy_codegen`.
- `scripts`: figure plotting and historical data-collection scripts.
- `LICENSES`: upstream license notices and their scope.
- `MANIFEST.json`: file sizes and SHA256 checksums of tracked assets.

Generated plots are written to `figs/` by the plotting scripts. Some
historical collection and solver scripts still require the original source
workspace; this directory cleanup does not establish full reproducibility.

## Quick start (Linux / WSL)

Create a Python environment and install the declared dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/nn_invariant/main.py --help
python src/openradioss/export_openradioss.py export-openradioss \
  --config examples/figure10_cann_csr/nn_cache/output/SR_output/material_package.json \
  --output /tmp/meunier_material.flat --nu 0.495
```

For OpenRadioss, set `OPENRADIOSS_ROOT` to the separately installed source/build
tree, then build the user library with
`bash src/openradioss/userlib/build.sh`.
Set the case launcher's `USERLIB` to the generated library if running the
historical launch scripts outside the original solver layout.

The scalar/vectorized single-thread CPU benchmark can be rerun with:

```bash
python examples/material_point/audit_material_point.py
```

It writes `material_point_rerun.json` alongside the original audit results.
Timing ratios depend on hardware and Python numerical backends.
PySR initializes a Julia environment; stochastic rediscovery does not
guarantee an identical expression to the frozen model.

## Symbolic constitutive code generation

`src/openradioss/sympy_codegen.py` converts a fixed invariant strain-energy
expression into double-precision Fortran and C kernels. SymPy differentiates
the energy and removes common subexpressions before source generation.
Energy, gradient and optional Hessian routines are separate, so an explicit
stress update evaluates only the gradient. Supported expressions include
constant powers, general division, square roots, exponentials and natural
logarithms, as well as polynomial and Laurent terms.

The OpenRadioss adapter generates matching Starter/Engine sources and a
build script using the existing user-library SDK. Model identifiers link
the compiled formula to its metadata and restart. Changing a supported
energy requires regeneration and compilation, without hand-written
derivatives. The existing coefficient/exponent table backend remains
available for compatible models and independent checks.

See `src/openradioss/README.md` for generation and build commands,
`examples/sympy_codegen/` for model inputs and validation results, and
`tests/README.md` for native C/Fortran verification. No Python or SymPy is
called inside the compiled Engine stress update. Domain sampling checks
numerical evaluability; it does not establish global material stability.

OpenRadioss is obtained separately from https://github.com/OpenRadioss/OpenRadioss.
Its license is preserved under `LICENSES/`. This does not assign the same
license to every author-owned file; licensing for those files is pending.

## Remaining release work

1. Replace author-specific absolute paths and reconcile the exporter vendored
   implementation with `src/nn_invariant`.
2. Pin dependency and solver versions; add portable run/build instructions.
3. Select source licenses and document dataset redistribution conditions.
4. Verify clean-environment discovery, package export and solver smoke runs.
5. Publish a validated tagged release and archive it with a persistent identifier.

Do not describe this snapshot as a complete reproducibility release until
these checks are completed. Experimental source-workbooks and article scans
are not included in this snapshot.
