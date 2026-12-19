# Implicit deformation of a perforated silicone-rubber plate

> This directory documents the preceding R3 package. The final two-term
> specimen run, with `K = 36.3943` MPa and logarithmic volumetric energy, is
> in [final_manuscript/specimen](../../final_manuscript/specimen).

This example supports main-text Fig. 6 and Fig. S4. The two-term PySR
energy was identified from homogeneous stress data and held fixed in the
plate analysis. CalculiX 2.23 uses the [generated material](../../src/calculix)
with quadratic volumetric energy and the consistent stress tangent.

| Input case | C3D6 elements | Nodes | Step size (ms) | Increments |
| --- | ---: | ---: | ---: | ---: |
| `coarse` | 2,962 | 2,589 | 0.9 | 200 |
| `fine` | 7,706 | 6,387 | 0.9 | 200 |
| `coarse_half_dt` | 2,962 | 2,589 | 0.45 | 400 |
| `coarse_slower` | 2,962 | 2,589 | 1.8 | 200 |

The slower ramp covers 0.36 s. The other cases cover 0.18 s. Each uses
implicit average-acceleration Newmark integration with prescribed upper-grip
vertical motion and a fixed lower grip. Six-node wedges have native two-point integration and consistent mass.
The reference specimen height is 82.5 mm.

## Inspect the archived results

From the repository root, run:

```sh
python3 examples/calculix_perforated/check_results.py --plot figures-calculix.pdf
```

The checker recovers the numerical field and path from archived displacements at
the first increasing 20 N crossing. The measured grip displacement was 57.3 mm.

| Case | Grip displacement (mm) | Projected path RMSE | Direct path RMSE |
| --- | ---: | ---: | ---: |
| Coarse | 57.8027 | 0.0764 | 0.0888 |
| Fine | 59.5725 | 0.0863 | 0.1002 |
| Half time step | 57.8051 | 0.0764 | 0.0888 |
| Doubled ramp duration | 57.7561 | 0.0761 | 0.0885 |

Halving the time step gives a normalized force-history RMS difference of
0.0334% and a recovered-path RMS difference of 9.74e-5. Doubling the ramp
duration lowers the kinetic-to-strain energy ratio at the crossing from
0.0280% to 0.0070%. The time step and duration controls use the coarse mesh.

Each case's results include the grip history, path and pointwise comparison
CSVs, the selected nodal displacement, and the analysis summary. Inputs
include the CalculiX decks and the matching mesh arrays used in
postprocessing. The [provenance record](results/fig6_provenance.json)
preserves the source hashes and original study identifiers.

The nominal stress calibration is attributed to Meunier et al. (2008),
*Polymer Testing* 27, 765–777, [doi:10.1016/j.polymertesting.2008.05.011](https://doi.org/10.1016/j.polymertesting.2008.05.011).
The specimen path values were digitized from Fig. 11 of Zhan et al. (2023),
*Journal of the Mechanics and Physics of Solids* 171, 105156,
[doi:10.1016/j.jmps.2022.105156](https://doi.org/10.1016/j.jmps.2022.105156).
The [archived numeric input](../perforated_specimen/inputs/coarse/zhan_fig11_experiment.csv)
contains 29 digitized points, one of which lies inside a hole and is excluded
by the fixed comparison mask.

## Rerun

Generate both native material sources with `--energy pysr` and link them
following the [CalculiX instructions](../../src/calculix). Build the executable
named `ccx_trace` with `--instrumentation accepted_states` to reproduce the
same postprocessing.

```sh
CASE=examples/calculix_perforated
WORK="$(mktemp -d)"
python3 "$CASE/run.py" --solver "$BUILD/ccx_trace" --case coarse \
  --accepted-states --work "$WORK/coarse"
python3 "$CASE/postprocess.py" --run "$WORK/coarse" --mesh "$CASE/inputs/coarse" \
  --energy pysr --states "$WORK/coarse/accepted_states.bin" --output "$WORK/analysis"
python3 "$CASE/postprocess.py" --self-check
```

Choose `fine` in the runner and `inputs/fine` in the postprocessor for the
fine mesh. Choose `coarse_half_dt` or `coarse_slower` in the runner and
`inputs/coarse` in the postprocessor for the loading controls. The native executable can run the
same decks with `--accepted-states` omitted. Use the traced executable and
unrounded state output for the paper's grip-force definition.

The force adds the moving-grip boundary-row inertia to the printed vertical
internal nodal force. Nodal displacements are interpolated between accepted
states before applying element least-squares gradient recovery, reference-area
nodal projection and barycentric path sampling. Holes remain gaps in the
path. The interpolated 20 N state is a kinematic estimate between time steps.

## Newton diagnostics

The numerical data in [results/newton](results/newton) report the two
production residual histories and the first-update errors at four
perturbation amplitudes. `check_results.py` reads these records and checks
the measured local order over the nonzero amplitudes.

For a fresh replay, link a solver named `ccx_mapping` with
`--instrumentation newton_mapping`, then run:

```sh
python3 "$CASE/newton.py" --solver "$BUILD/ccx_mapping" --work "$WORK/newton" --workers 2
```

The replay uses the coarse mesh and reference times 0.090 and 0.135 s. It
compares the accepted histories before each selected increment, refines the
reference solution at that increment and records the error after one full
Newton update. Raw solver files from the two-time replay can occupy several
gigabytes. Compiler and library versions can affect roundoff in the smallest
errors.


## Independent material check

On Linux or WSL with GNU Fortran and PyTorch, regenerate the independent
stress, tangent, rotation and directional finite-difference check.

```sh
python3 "$CASE/verify_material.py" --generated "$BUILD/generated" \
  --output "$WORK/material-check.json"
```

[Archived check](results/independent_material_check.json) records the five
deformation states and componentwise differences. The
[earlier Laurent example](https://github.com/guanjiashen/hyperelasticity-symbolic-discovery/tree/dd5de64f1f155ec46583bf78da17bc4641b9aa99/examples/calculix_perforated)
is available at the previous commit.
