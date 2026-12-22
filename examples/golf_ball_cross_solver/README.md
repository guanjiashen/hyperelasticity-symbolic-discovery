# Golf-ball impact comparison

This example supports Figure 5 and SI Appendix section S3.1. It compares
LS-DYNA R11.2's built-in Arruda--Boyce material (AB) with the two-term
symbolic strain energy (SR) in OpenRadioss. Both runs use the logarithmic
volumetric energy `U = K*(J - 1 - log(J))`. The reconstructed bonded core and
cover, fixed grooved plate, and nominal 25 ns integration step are described
in the manuscript.

The primary OpenRadioss input decks are under `inputs_openradioss/`; the
LS-DYNA reference decks are under `inputs/`. The archived primary results,
including both meshes, are under `results/`. Geometry and shared mesh data
used by the rendering code are in `inputs_openradioss/`; the rendering helpers
are in `postprocessing/`.

The final OpenRadioss material model is `models/SR.json`; its generated
library source is under `generated/SR/`. `core.meta` and `cover.meta` are the
matching package metadata. The final impact decks use `Ismstr=4`; the
single-element strain audit is in
[`final_manuscript/nonproportional_strain`](../../final_manuscript/nonproportional_strain).

## Independent invariant gradients (SI S4)

From the repository root, with the Linux verification environment and GFortran:

```sh
python examples/golf_ball_cross_solver/check_gradients.py --output build/golf_gradients.json
```

The script generates the two Fortran gradient routines for each of
[AB](models/AB.json) and [SR](models/SR.json). It checks the SR routines
against the archived impact source, then compiles just the gradient routines
in a temporary directory. AB here is the analytical five-term series for an
independent derivative test, **not** LS-DYNA's implementation. This check
requires neither solver and does not test the strain interface.

For each core and cover energy, the 128 invariant pairs are
`I1 = 3 + 47*k/127`, `I2 = 3 + 623*((73*k) mod 128)/127`, `k = 0,...,127`.
The reference evaluates the original decimal polynomials with mpmath at
80 decimal digits and differentiates with respect to each invariant.
At each state we divide the largest absolute component error by the larger
of 1 MPa and the largest absolute reference component. The maximum over all
512 evaluations was `2.2043769013851856e-16` in the original run.

[Original per-law results](results/fixed_energy_validation.json) retain the
hashes of the original full libraries. Standalone builds need not have the
same binary hashes or bitwise errors. The scaled tolerance is `3e-12`.

## Reproduce the table and figures

Run from the repository root with Python 3.10 or later, NumPy and Matplotlib.

```
python examples/golf_ball_cross_solver/compare.py --output /tmp/golf-table.csv
python examples/golf_ball_cross_solver/plot_histories.py /tmp/golf-plots
python examples/golf_ball_cross_solver/render_sequences.py /tmp/golf-plots
```

For the final SI Computer Modern labels, use the
[optional typesetting step](../../REPRODUCING.md#publication-labels).

The comparison checks the archived LS-DYNA deck hashes and the exact
reconstructed OpenRadioss histories, recovers the unfiltered force, centroid
velocity and internal energy, and compares all six computed quantities on
each mesh. [Coarse and fine](results/comparison.csv) tables report signed
differences as `100*(SR/AB - 1)`. The peak-force differences are +2.62% and
-0.37%, respectively. Positive normal force is along the plate normal. The
force is taken from LS-DYNA's contact resultant or calculated as the
derivative of OpenRadioss's contact impulse. Contact duration uses the first
and last samples above 0.1% of the peak force, with a floor of 0.01 N. The
archived runs used different thread counts, so their wall times document the
individual configurations.

The LS-DYNA ASCII history can be re-extracted without either solver:

```
python examples/golf_ball_cross_solver/postprocess_lsdyna.py \
  examples/golf_ball_cross_solver/results/fine/lsdyna_ascii \
  /tmp/golf-fine-history --no-fields
```

## Rerun both solvers

[run_impact.py](run_impact.py) builds the OpenRadioss law, runs both
meshes, extracts the LS-DYNA and OpenRadioss histories and fields, and
compares them with the reference. See the [commands and solver
environments](../../REPRODUCING.md#impact-and-single-element-solvers).
The [independent comparisons](../../data/reproduction/impact/) include
all four time histories and the 12 entries of the comparison table.

## Rerun the reference

The [coarse](inputs/coarse/main.k) and [fine](inputs/fine/main.k) LS-DYNA
decks are self-contained. Copy one deck to a fresh run directory and run with
a separately licensed double-precision LS-DYNA SMP executable. Set the
environment variable below to its executable path.

```
"$LS_DYNA_SMP" i=main.k memory=80m ncpu=8
```

Run [postprocess_lsdyna.py](postprocess_lsdyna.py) on that directory. Omit the
**--no-fields** flag and install **lasso-python** to extract diameter and field
diagnostics from the regenerated **d3plot** family. The input decks use
**\*MAT_127**, frictionless single-sided contact (**SOFT=1**, **SOFSCL=0.001**)
and no mass scaling.
