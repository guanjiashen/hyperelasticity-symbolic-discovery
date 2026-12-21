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
