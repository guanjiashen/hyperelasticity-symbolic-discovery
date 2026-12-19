# SymPy-generated OpenRadioss materials

This directory generates model-specific constitutive code for Starter and Engine.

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
  --config /path/to/model.json \
  --output generated/model --openradioss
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
model metadata. Starter reads it only in
`PACKAGE` mode, checks the full model SHA256, and computes the initial modulus
from the generated gradient. Engine checks a 64-bit model identifier carried
by the fresh Starter restart, then uses the existing stress-update code with
the generated gradient. No forward energy or Hessian is evaluated in the
Engine callback. Use the same generated library for Starter and Engine;
changing the formula requires regeneration, rebuilding and a new Starter run.
Use metadata and a fresh restart from the same generated library.

The final impact comparison uses `Ismstr=4`, where OpenRadioss supplies the
solver's accumulated total strain through `EPS`. The generated adapter treats
that tensor as the left logarithmic strain. A single-element nonproportional
audit, including an optional `Ismstr=10` deformation-gradient variant, is
archived in
[`final_manuscript/nonproportional_strain`](../../final_manuscript/nonproportional_strain).

```sh
python src/openradioss/sympy_codegen.py \
  --config /path/to/model.json \
  --output generated/model --openradioss --build \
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

## Several materials in one library

```sh
python src/openradioss/sympy_bundle.py \
  --config /path/to/materials.json \
  --output generated/library --build --openradioss-root /path/to/OpenRadioss
```

The configuration maps material names to fixed model configurations under
`materials`. The bundle contains a generated gradient for each material.
Starter matches each metadata package to its compiled energy and obtains its
initial shear modulus from that gradient. Engine selects the matching gradient
using the restart identity. The shared stress update and volumetric extension
are identical across materials.

`bundle.json` records source hashes and each material's identity and metadata
path. Generated metadata lives in `models/<name>/material.flat`; copy each
package under a distinct filename beside its material card. Names must be
ASCII identifiers and energy identities must be distinct. The generator owns
the bundle's `models` directory and fixed top-level source/build filenames.
Regeneration removes stale generated models and the compiled library; unrelated
top-level files survive. Validation failure preserves the previous bundle.

The Engine template is derived from the OpenRadioss USER01 integration and
uses the separately installed solver SDK. Its upstream AGPL notice is retained
under `LICENSES`.
