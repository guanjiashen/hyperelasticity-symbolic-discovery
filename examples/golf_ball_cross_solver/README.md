# Golf-ball impact comparison

This example supports Figure 5 and SI Appendix section S3.1. It compares
LS-DYNA R11.2's built-in Arruda–Boyce material (AB) with the two-term
symbolic strain energy (SR) in OpenRadioss. Both runs use the reconstructed
bonded core and cover, a fixed grooved plate, and a nominal 25 ns integration
step through 1 ms. The coarse and fine ball meshes have 49,739 and 104,296
tetrahedra, respectively. The geometry is based on the dimensions and loading
reported by Liu, Quinn, and Bergstrom at the 2012 International LS-DYNA Users
Conference.

The current OpenRadioss runs use the quadratic volumetric energy
\(U=\kappa(J-1)^2/2\), selected by `IFORM=1` in both `USER01` layer cards.
The isochoric energy, layer scaling, contact inputs and shared geometry come
from the original SR runs. The LS-DYNA reference histories are reused from the
existing archive. This setup compares the two discrete solver configurations.

## Reproduce the table and figures

Run from the repository root with Python 3.10 or later, NumPy and Matplotlib.

~~~
python examples/golf_ball_cross_solver/compare.py --output /tmp/golf-table.csv
python examples/golf_ball_cross_solver/plot_histories.py /tmp/golf-plots
python examples/golf_ball_cross_solver/render_sequences.py /tmp/golf-plots
~~~

The default comparison checks the archived LS-DYNA deck hashes and the exact
reconstructed OpenRadioss inputs. It decompresses the archived quadratic
history, verifies its SHA-256 digest, recovers the unfiltered force, centroid
velocity and internal energy, and compares all six computed quantities on
each mesh with their archived values. The [quadratic results](results/quadratic)
include the OpenRadioss histories, diameters at all 41 saved field times,
selected coordinates and von Mises stresses, and run provenance. The selected
plots use the connectivity of the shared mesh. The
[quadratic manuscript panels](figures/quadratic) show Figure 5 and Figures S2–S3.

[Coarse](results/quadratic/coarse/comparison.csv) and
[fine](results/quadratic/fine/comparison.csv) tables report signed differences
as $100(\mathrm{SR}/\mathrm{AB}-1)$. The peak-force differences are +3.20% and
+0.41%, respectively. Positive normal force is along the
plate normal. The force is taken from LS-DYNA's contact resultant or
calculated as the derivative of OpenRadioss's contact impulse. Contact
duration uses the first and last samples above 0.1% of the peak force, with
a floor of 0.01 N. The archived runs used different thread counts, so their
wall times document the individual configurations. The current OpenRadioss
timings are under `runtime` in each quadratic run record.

Supply `--volumetric miehe` to any of the three commands to produce the
earlier `IFORM=2` results. The earlier OpenRadioss series and published
comparison remain under [results](results), together with the shared
LS-DYNA reference series. The older panels are directly under [figures](figures).

The LS-DYNA ASCII history can be re-extracted without either solver.
Use the same command with the coarse directory for its history.

~~~
python examples/golf_ball_cross_solver/postprocess_lsdyna.py \
  examples/golf_ball_cross_solver/results/fine/lsdyna_ascii \
  /tmp/golf-fine-history --no-fields
~~~

## Rerun the solvers

The [coarse](inputs/coarse/main.k) and [fine](inputs/fine/main.k) LS-DYNA
decks are self-contained. Copy one deck to a fresh run directory and run
with a separately licensed double-precision LS-DYNA SMP executable. Set
the environment variable below to its executable path.

~~~
"$LS_DYNA_SMP" i=main.k np=8 memory=80m
~~~

Run [postprocess_lsdyna.py](postprocess_lsdyna.py) on that directory. Omit
the **--no-fields** flag and install **lasso-python** to extract diameter
and field diagnostics from the regenerated **d3plot** family. The input
decks use **\*MAT_127**, frictionless single-sided contact (**SOFT=1**,
**SOFSCL=0.001**) and no mass scaling. The input generator can reconstruct
the fine deck from the shared mesh.

~~~
python examples/golf_ball_cross_solver/build_golf_dyna.py \
  examples/golf_ball_impact/inputs/fine/geometry.npz /tmp/golf-fine.k \
  --mesh fine --soft 1 --penalty 0.01 --contact thickness
~~~

To reconstruct and verify the quadratic OpenRadioss inputs without a solver,
run the following command. It changes only the two volumetric-form digits in
the archived Starter deck and verifies the resulting inputs against the current
run's recorded hashes. Use the same command with `--mesh coarse` and a new work
directory for the other mesh.

~~~
python examples/golf_ball_cross_solver/run_quadratic.py --mesh fine \
  --work /tmp/golf-quadratic-fine-inputs --prepare-only
~~~

For a fresh run under Linux, install OpenRadioss and its GNU Fortran user-library
SDK and set `OPENRADIOSS_ROOT` to the installation. The runner builds the shared
library from the included Fortran sources, runs Starter and Engine with a fresh
restart, and converts the resulting time history to CSV. `--cpus` optionally
sets Linux CPU affinity. The packaged figure regeneration uses frozen histories
and fields from the recorded runs.

~~~
python examples/golf_ball_cross_solver/run_quadratic.py --mesh fine \
  --work /tmp/golf-quadratic-fine
~~~

The [OpenRadioss case directory](../golf_ball_impact) supplies the shared meshes,
material configurations, generated Fortran and original trial-1 SR inputs.
