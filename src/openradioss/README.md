# NN_invariant OpenRadioss integration

This directory contains the Starter-facing deployment wrapper for the
NN_invariant invariant hyperelastic workflow.

## SymPy code-generation backend

`sympy_codegen.py` turns a frozen symbolic energy into compiled native scalar
evaluators. It accepts either the existing material-package JSON containing
`constitutive.isochoric_energy`, or a JSON object with `energy` and optional
fixed `parameters`. It parses an arithmetic AST whitelist without evaluating
input Python source. Supported operations are `+`, `-`, `*`, `/`, constant real
powers (`**`, also accepting `^`), and one-argument `exp`, `log`, and `sqrt`.
Power exponents must be fixed finite real numbers of magnitude at most 1000.
Unknown symbols, variable exponents, attributes, subscripts and other function
calls are rejected. Input invariants are named `I1` and `I2`.
Code generation alone requires NumPy and SymPy; the native verification tests
also use `mpmath`. Discovery dependencies such as PyTorch and PySR are not
needed to generate code from a frozen expression.

```sh
python src/openradioss/sympy_codegen.py \
  --config examples/sympy_codegen/two_term_laurent.json \
  --output generated/two_term --openradioss
```

The preprocessing steps are:

1. Substitute fixed parameters and subtract the reference energy at `(3,3)`.
2. Compute first and second invariant derivatives with `sympy.diff`.
3. Fix numerical coefficients to 17 significant decimal digits, reuse shared
   negative-integer-power reciprocals, and apply deterministic SymPy common
   subexpression elimination independently to energy, gradient and Hessian.
4. Print Fortran 95 and C99 routines with double-precision arithmetic.
5. Optionally generate a model-specific OpenRadioss `PACKAGE` adapter and build
   it using the separately installed user-library SDK.

Files are `sr_generated.f90`, `sr_generated.c`, `sr_generated.h` and
`model.json`. Functions are `sr_energy(i1,i2,w)`,
`sr_gradient(i1,i2,w1,w2)` and `sr_hessian(i1,i2,w11,w12,w22)`. Fortran uses
ordinary scalar reference arguments; C uses scalar value inputs and pointer
outputs. `--no-hessian` omits the Hessian kernel. `--language fortran` or
`--language c` selects standalone output; `both` is the default. An
`--openradioss` request always supplies the embedded Fortran gradient needed
by USER01, including when standalone C output is selected.
After input validation succeeds, regeneration removes only the backend's
fixed generated filenames, including any old `libraduser_sympy.so`, before
writing the selected targets. Unrelated files remain untouched. Thus changing
the model, output language, adapter or Hessian option cannot leave an old
generated kernel/library masquerading as a current artifact. The metadata
hash list contains only source artifacts emitted by the current invocation.

The optional adapter consists of `lecmuser01.f90`, `luser01.f90`, `build.sh`,
`material.flat`, and a sample material card. The flat file contains generated
model metadata, not a polynomial approximation. Starter reads it only in
`PACKAGE` mode, checks the full model SHA256, and computes the initial modulus
from the generated gradient. Engine checks a 64-bit model identifier carried
by the fresh Starter restart, then uses the existing stress-update code with
the generated gradient. No forward energy or Hessian is evaluated in the
Engine callback. Use the same generated library for Starter and Engine;
changing the formula requires regeneration, rebuilding and a new Starter run.
Existing table-backend packages and restarts are intentionally incompatible
with a generated-model library.

```sh
python src/openradioss/sympy_codegen.py \
  --config examples/sympy_codegen/general_energy.json \
  --output generated/general --openradioss --build \
  --openradioss-root /path/to/OpenRadioss
```

Only preprocessing needs Python/SymPy. `model.json` records the canonical
energy, derivative expressions, model/generator/file SHA256 values, SymPy
version, generation settings and sampled domain checks. Generation requires
finite real reference energy/derivatives and a positive initial shear
modulus. Energy and derivatives are screened on a 17-by-17 invariant grid
within `validation_domain` (or the package's invariant ranges). Callers must
remain within the real, finite domain of their formula; finite grid screening
does not prove global admissibility, ellipticity or stability. This backend
does not silently convert an arbitrary function to integer-power terms.

See `examples/sympy_codegen/README.md` for standalone compilation, current
material coefficients, and the non-polynomial implementation example.

## Table-driven backend

The OpenRadioss side calls:

```bash
python3 src/openradioss/export_openradioss.py export-openradioss \
  --config nn_openradioss_config.json \
  --output nn_cache/material.flat \
  --nu 0.495
```

`--config` may be either:

- an existing NN_invariant `material_package.json`; or
- an OpenRadioss workflow config like `examples/nn_openradioss_config.json`.

The wrapper writes a flat `NN_INVARIANT_MATERIAL_V1` file.  Each term stores a
coefficient and the integer powers of `I1` and `I2`:

- `INVARIANT_POLYNOMIAL_TERMS_V1`: all powers are non-negative.
- `INVARIANT_LAURENT_TERMS_V1`: same layout, but powers may be negative
  (for example `-1.688/I2` produced when PySR uses `/` or when post-fit
  pruning keeps such a term).  Since the isochoric invariants satisfy
  `I1, I2 >= 3`, negative powers are always well defined.

The exporter picks the tag automatically.  Starter reads those terms into
`UPARAM`; Engine evaluates the derivatives numerically and does not import
Python, PyTorch, PySR, Julia, or JSON. In this table backend, expressions that are not sums of
`coef * I1**p * I2**q` (for example `1/(I1+I2)`, `exp(I1)`) are rejected at
export time with a clear error.

## Workflow config options

The `train` block maps to `main.py` arguments:

| key | CLI | note |
| --- | --- | --- |
| `hidden_neurons` | `--hidden-neurons` | single hidden layer width (legacy) |
| `hidden_layers` | `--hidden-layers N1 N2 ...` | widths of all hidden layers, e.g. `[16, 16, 8]`; overrides `hidden_neurons` |
| `activation`, `optimizer`, `learning_rate`, `epochs`, `print_every`, `lbfgs_max_iter`, `lbfgs_history_size`, `random_seed` | same name | |
| `synthetic_model`, `synthetic_point_count`, `synthetic_noise_std`, `synthetic_*_range` | same name | only with `"workflow": "synthetic"` |
| `mooney_rivlin_c10/c01`, `ogden_mu/alpha`, `arruda_boyce_mu`, `arruda_boyce_lambda_m` | same name | synthetic model parameters |

The `symbolic` block maps to `Symbolic_Regression/nn_to_symbolic.py pipeline`:

| key | CLI | default |
| --- | --- | --- |
| `binary_operators` | `--binary-operators` | `["+", "-", "*"]` |
| `unary_operators` | `--unary-operators` | `["square"]` |
| `simplify_expression` | `--simplify-expression` | `false` |
| `simplify_rmse_tolerance` | `--simplify-rmse-tolerance` | `0.02` |
| `simplify_energy_weight` | `--simplify-energy-weight` | `0.0` |
| `simplify_stress_weight` | `--simplify-stress-weight` | `1.0` |
| `niterations`, `population_size`, `populations`, `maxsize`, `seed`, `deterministic`, `energy_loss_weight`, `stress_loss_weight`, `bulk_kappa`, `*_points`, `*_stretch_range`, `singularity_threshold`, `fit_python`, `export_python`, `valanis_landel`, `skip_experiment_prediction` | same name | |

`simplify_expression` enables the post-fit pruning step: additive terms of the
best PySR expression are removed greedily, the remaining coefficients are
refitted, and the simpler model is accepted while the selection score does not
rise by more than `simplify_rmse_tolerance`.  The result is written to
`SR_output/simplification_summary.json` (raw expression in
`raw_best_equation.txt`), and the exporter prints the removed terms.

Only `+ - * /` and `square`/`cube` are accepted by default because the Engine
evaluator handles integer-power monomials only.  Set
`"allow_non_polynomial_operators": true` to pass other operators through to
PySR; export then fails if the selected expression cannot be decomposed.

The exporter prints a deployment summary (network layout, pruning result,
exported terms, shear/bulk moduli) after writing the flat file, and
`doctor --config ...` reports the resolved pipeline options.

Runtime environment:

- `PACKAGE` mode only needs OpenRadioss and the user material shared library.
- `TRAIN` mode needs Python with the dependencies in `requirements.txt`, and
  PySR needs a working Julia installation.
- `RAD_NN_PYTHON` can point Starter to the desired Python interpreter.
- `RAD_NN_EXPORTER` can override the exporter script path.
- The workflow config may include an `environment` object.  This is the
  preferred place to set PySR/Julia variables such as `PYTHON_JULIAPKG_EXE`,
  `PYTHON_JULIAPKG_PROJECT`, and `JULIA_DEPOT_PATH` so Julia writes into the
  case cache instead of a read-only virtual environment.
- Existing `material.flat` and `material_package.json` files are reused by
  default.  Set `force_retrain: true` to force regeneration.

The bundled discovery source snapshot is under `src/nn_invariant`. It intentionally
excludes virtual environments, caches, generated plots, checkpoints, and
training data.  Two files carry an OpenRadioss-specific patch that must be
kept when re-syncing from the upstream NN_invariant tree: `main.py` and
`Symbolic_Regression/modules/config.py` read `NN_INVARIANT_OUTPUT_DIR` so the
pipeline writes into the case cache instead of the source tree.

Re-sync recipe:

```bash
rsync -a --delete \
  --exclude '__pycache__/' --exclude '*.pyc' --exclude '.venv/' --exclude '.trash/' \
  --exclude 'output/' --exclude 'FEM/' --exclude 'synthetic_data/' \
  --exclude 'notes.md' --exclude 'SR_notes.md' --exclude 'run_fem.sh' \
  --exclude 'copy_output_to_windows.sh' \
  /path/to/NN_invariant/ src/nn_invariant/
# then re-apply the NN_INVARIANT_OUTPUT_DIR patch in main.py and modules/config.py
```
