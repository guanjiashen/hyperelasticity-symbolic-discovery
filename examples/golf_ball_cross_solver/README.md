# Golf-ball impact comparison

This example supports Figure 5 and SI Appendix section S2.1. It compares
LS-DYNA R11.2's built-in Arruda–Boyce material (AB) with the two-term
symbolic strain energy (SR) in OpenRadioss. Both runs use the reconstructed
bonded core and cover, a fixed grooved plate, and a 25 ns time step through
1 ms. The coarse and fine ball meshes have 49,739 and 104,296 tetrahedra,
respectively. The geometry is based on the dimensions and loading reported
by Liu, Quinn, and Bergstrom at the 2012 International LS-DYNA Users Conference.

## Reproduce the table and figures

Run from the repository root with Python 3.10 or later, NumPy and Matplotlib.

~~~
python examples/golf_ball_cross_solver/compare.py --output /tmp/golf-table.csv
python examples/golf_ball_cross_solver/plot_histories.py /tmp/golf-plots
python examples/golf_ball_cross_solver/render_sequences.py /tmp/golf-plots
~~~

The comparison script checks the LS-DYNA deck hashes and reconstructs the
OpenRadioss histories from their original trial-1 solver output before
calculating the table. The archived results include the unfiltered force,
centroid velocity and internal energy, along with the normal diameter at
all saved states. Selected coordinates, tetrahedral connectivity and von
Mises stresses are included for the section and surface plots. The final
manuscript panels are under [figures](figures).

[comparison.csv](results/comparison.csv) reports signed differences
as $100(\mathrm{SR}/\mathrm{AB}-1)$. Positive normal force is along the
plate normal. The force is taken from LS-DYNA's contact resultant or
calculated as the derivative of OpenRadioss's contact impulse. Contact
duration uses the first and last samples above 0.1% of the peak force, with
a floor of 0.01 N. [timings.json](results/timings.json) records the wall
times and thread counts separately for each solver. These configurations
use different thread counts.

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

For the SR run, install OpenRadioss and its GNU Fortran user-library SDK.
Set **OPENRADIOSS_ROOT** to that installation. Use the same command with
**--mesh coarse** and a separate empty work directory for the coarse run.

~~~
python scripts/run_sympy_fe.py --case golf_ball_impact --model SR \
  --mesh fine --threads 4 --work /tmp/golf-sr-fine
~~~

The [OpenRadioss case directory](../golf_ball_impact) contains shared meshes,
material configurations, generated Fortran and original trial-1 SR inputs. Its
OpenRadioss AB results document the earlier solver-specific comparison.
