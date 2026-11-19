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
The emitted `material.flat` contains the generated-model identity and
reference constants. Copy it to the case directory and use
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
model's 64-bit restart identifier. Always create a matching Starter restart.

For standalone kernels, compile without OpenRadioss:

```sh
gfortran -O3 -shared -fPIC generated/two_term/sr_generated.f90 -o generated/two_term/sr_fortran.so
gcc -std=c99 -O3 -shared -fPIC generated/two_term/sr_generated.c -lm -o generated/two_term/sr_c.so
```

The scalar functions are `sr_energy`, `sr_gradient`, and `sr_hessian`.
Fortran uses ordinary scalar reference arguments; C uses scalar input values
and pointers for its outputs. Engine calls the gradient-only routine, so it
does not evaluate forward energy or second derivatives at every point.

The independent compiled-code tests cover five expression classes with
80-digit numerical differentiation. Full structural predictions and cost
measurements are recorded in `../perforated_specimen`, `../golf_ball_impact`
and `../neural_timing`. See `../../VERIFICATION.md` for the measured checks.
