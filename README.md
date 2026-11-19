# Hyperelasticity Symbolic Discovery

Source, experimental inputs and frozen results for discovering compact
hyperelastic energies and evaluating them in OpenRadioss.

## Constitutive deployment

All full-history finite-element predictions use **SymPy-generated Fortran gradients**.
A fixed energy expression is differentiated, common subexpressions are removed,
and matching Starter/Engine sources are compiled with the OpenRadioss SDK.
Starter validates the model metadata and creates a fresh restart. Engine checks
the model identity and calls the compiled gradient during stress updates.
Python and SymPy run before the solver. New expressions require regeneration,
compilation and a fresh Starter run.

```sh
python -m pip install -r requirements.txt
python src/openradioss/sympy_codegen.py \
  --config examples/sympy_codegen/two_term_laurent.json \
  --output generated/two_term --openradioss --build \
  --openradioss-root /path/to/OpenRadioss
python -m unittest discover -s tests -p 'test_sympy*.py' -v
```

For multi-material models, `sympy_bundle.py` compiles several fixed energies
into one library, with separate model identities for each material.
See [the generator guide](src/openradioss/README.md).

## Finite-element examples

| Example | Energies | Meshes | Full duration |
| --- | --- | --- | --- |
| [Perforated specimen](examples/perforated_specimen) | Two-term Laurent and five-term comparison | 2,962 / 7,706 prisms | 0.180 s |
| [Golf-ball impact](examples/golf_ball_impact) | Five-term Arruda–Boyce and two-term SR, each with core and cover | 49,739 / 104,296 tetrahedra | 1 ms |
| [Neural timing](examples/neural_timing) | NN8, NN4x2 and generated two-term SR | 2,962 prisms | Initial 0.020 s |

The FE directories contain fixed expression configurations, generated sources,
input decks, meshes, solver histories/logs and numerical summaries. Large raw
animation series, solver binaries, shared libraries and binary restarts are
regenerated locally. Golf timings use three serial paired trials per mesh;
neural timings use three balanced cyclic rounds. Hardware affects timings.

Install [OpenRadioss](https://github.com/OpenRadioss/OpenRadioss) separately,
including the GNU Fortran user-library SDK and history/animation converters.
The validation solver is `OpenRadioss-latest-20251211`, double precision.

```sh
export OPENRADIOSS_ROOT=/path/to/OpenRadioss
python scripts/run_sympy_fe.py --case perforated_specimen --model two_term \
  --mesh coarse --threads 4 --work /tmp/perforated-two-term
python scripts/run_sympy_fe.py --case golf_ball_impact --model SR \
  --mesh fine --threads 4 --cpus 0-3 --work /tmp/golf-sr-fine
```

Every run uses an empty work directory, generates/compiles its material library,
and runs Starter afresh before Engine. `--stop` is available for short
implementation smoke checks; the default uses the full published duration.
The perforated inputs retain automatic stable steps. Golf inputs retain the
nodal stability check and a 25 ns ceiling. Neither uses mass scaling.

The full suite runner executes both models and meshes. The golf suite uses
the published three-round paired order:

```sh
python scripts/run_fe_suite.py --case perforated_specimen --work /tmp/perforated-suite
python examples/perforated_specimen/postprocess.py --runs /tmp/perforated-suite \
  --solver "$OPENRADIOSS_ROOT" --figures /tmp/perforated-figs
python scripts/run_fe_suite.py --case golf_ball_impact --threads 4 --cpus 0-3 \
  --work /tmp/golf-suite
python examples/golf_ball_impact/postprocess.py --runs /tmp/golf-suite \
  --solver "$OPENRADIOSS_ROOT" --stage /tmp/golf-analysis --figures /tmp/golf-figs
python examples/neural_timing/run.py --work /tmp/neural-cost
```

The frozen perforated results can be reprocessed without rerunning the solver
using `--runs examples/perforated_specimen/results --name FIG10_CANN_CSR`.
The extractor decompresses the retained selected/adjacent VTK fields as needed.
Golf field postprocessing requires the regenerated animation series.

## Source and data

- `src/nn_invariant`: neural training, symbolic search and term selection.
- `src/openradioss`: expression parser, SymPy code generator, multi-material
  bundler and shared stress-update template.
- `data/experimental`: homogeneous calibration measurements and provenance.
- `data/discovery`: retained discovery checkpoints and fit diagnostics.
- `data/figure_data`: frozen homogeneous-fit plotting tables; FE plots and
  their source results are inside the corresponding examples.
- `tests`: independent native C/Fortran checks and bundle checks.
- `VERIFICATION.md`: measured validation results and their scope.
- `MANIFEST.json`: file sizes and SHA256 checksums.

Stochastic rediscovery can select different energies. Frozen configurations
allow constitutive code and FE cases to be reproduced without rediscovery.
Sampled domain checks establish numerical consistency at tested states; they
do not prove global material stability. Dataset attribution and licensing
scope are documented under `data` and `LICENSES`.
