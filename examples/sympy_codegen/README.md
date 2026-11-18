# SymPy expression-to-native-code examples

`two_term_laurent.json` contains the new silicone-rubber energy with fixed
coefficients. `general_energy.json` demonstrates square roots, exponentials,
logarithms and a denominator containing a sum. The latter is an implementation
example, not a fitted constitutive model or a paper prediction.

From the repository root:

```sh
python src/openradioss/sympy_codegen.py \
  --config examples/sympy_codegen/two_term_laurent.json \
  --output generated/two_term --openradioss
python src/openradioss/sympy_codegen.py \
  --config examples/sympy_codegen/general_energy.json \
  --output generated/general --openradioss
```

Both commands generate standalone double-precision Fortran and C kernels,
a reproducibility record `model.json`, and an OpenRadioss `PACKAGE` adapter.
The emitted `material.flat` is metadata for the generated energy, not a
coefficient/exponent approximation. Copy it to the case directory and use
the emitted `material_card.rad` as the material-card template. Density, bulk
modulus and loading must be chosen for the actual physical application.

With OpenRadioss and its GNU Fortran user-library SDK installed separately:

```sh
export OPENRADIOSS_ROOT=/path/to/OpenRadioss
bash generated/two_term/build.sh
```

This produces `generated/two_term/libraduser_sympy.so`; select that library
for **both Starter and Engine**, run Starter afresh with the matching generated
metadata, then run Engine using that restart and the same library. A changed
energy requires regeneration, rebuilding and a fresh Starter run. The
generated Starter checks the full model SHA256; Engine checks the generated
model's 64-bit restart identifier. An old table-backend restart cannot be used.

For standalone kernels, compile without OpenRadioss:

```sh
gfortran -O3 -shared -fPIC generated/two_term/sr_generated.f90 -o generated/two_term/sr_fortran.so
gcc -std=c99 -O3 -shared -fPIC generated/two_term/sr_generated.c -lm -o generated/two_term/sr_c.so
```

The scalar functions are `sr_energy`, `sr_gradient`, and `sr_hessian`.
Fortran uses ordinary scalar reference arguments; C uses scalar input values
and pointers for its outputs. Engine calls the gradient-only routine, so it
does not evaluate forward energy or second derivatives at every point.

`validation_summary.json` records the native-code and OpenRadioss checks.
The native audit uses five model classes and 140 states per class for each
language, with independently written energies and 80-digit numerical
differentiation as the reference. The separate solver smoke uses the
two-term law and an exponential/logarithmic test law; it does not rerun the
entire historical structural-validation dataset. See `tests/README.md` for
the portable native validation command.

`timing_summary.json` reports nine fresh, balanced OpenRadioss runs for
NN8, NN4x2 and the generated two-term gradient, using the same callback,
mesh, 100 ns step and initial 0.0200 s interval. It contains individual
trials, median/range statistics, timer definitions and numerical audits.
The timing targets the generated gradient in the common callback rather
than the separate generated adapter's model checks. It is independent
of the full-ramp structural predictions made with the table backend.
