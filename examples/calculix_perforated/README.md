# Implicit deformation of a perforated silicone-rubber plate

This example supports main-text Fig. 6 and the corresponding SI mesh and
time-step comparison. The two-term Laurent energy was calibrated against
homogeneous stress data and kept fixed for the plate test. CalculiX 2.23
uses the native stress and consistent tangent from the [material sources](../../src/calculix).

| Input case | C3D6 elements | Nodes | Step size (ms) | Increments |
| --- | ---: | ---: | ---: | ---: |
| `coarse` | 2,962 | 2,589 | 0.9 | 200 |
| `fine` | 7,706 | 6,387 | 0.9 | 200 |
| `coarse_half_dt` | 2,962 | 2,589 | 0.45 | 400 |

All cases cover physical time 0.18 s with implicit average-acceleration
Newmark integration, prescribed upper-grip vertical motion, and a fixed lower
grip. Six-node wedges have native two-point integration and consistent mass.
The reference specimen height is 82.5 mm.

## Inspect the archived results

From the repository root, run:

```sh
python3 examples/calculix_perforated/check_results.py --plot figures-calculix.pdf
```

The checker recovers the numerical field and path from the archived
displacement at the first increasing 20 N crossing. Its plot includes the
coarse and fine fields, the path comparison and both Newton diagnostics. The
coarse result gives a 56.646581 mm grip displacement and path RMSE
0.0688399351 at 28 experimental locations. The reported grip displacement in
the experiment was 57.3 mm. The native coarse run took 28.759 s on one
thread, recorded in [execution.json](results/coarse/execution.json).
The [archived temporal check](results/time_convergence_coarse.json) records
a 0.0310% normalized RMS difference for the force history and an RMS
difference of 0.0001734 for the projected stretch path when halving the time step.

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

Build the native executable following the [CalculiX instructions](../../src/calculix).
Build a second executable named `ccx_trace` with
`--instrumentation accepted_states` to reproduce the same postprocessing.

```sh
CASE=examples/calculix_perforated
WORK="$(mktemp -d)"
python3 "$CASE/run.py" --solver "$BUILD/ccx_trace" --case coarse \
  --accepted-states --work "$WORK/coarse"
python3 "$CASE/postprocess.py" --run "$WORK/coarse" --mesh "$CASE/inputs/coarse" \
  --states "$WORK/coarse/accepted_states.bin" --output "$WORK/analysis"
python3 "$CASE/postprocess.py" --self-check
```

Choose `fine` in the runner and `inputs/fine` in the postprocessor for the
fine mesh. Choose `coarse_half_dt` in the runner and `inputs/coarse` in the
postprocessor for the time-step check. The native executable can run the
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
