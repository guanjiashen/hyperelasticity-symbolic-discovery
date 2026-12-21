# Constitutive discovery and pruning (Figures 2–4)

The current manuscript's plotting inputs are in
[`data/figure_data/current`](../../data/figure_data/current). These examples
use the same sampling grids for training checks, symbolic search and plotting.
The [full run instructions](../../REPRODUCING.md#training-and-symbolic-search)
cover all six fits, the 12 Arruda–Boyce starts and 280 PySR searches.
Run `python examples/discovery/check_training.py` and
`python examples/discovery/check_searches.py` to verify the
[rerun records](../../data/reproduction).

| Figure | Frozen records |
| --- | --- |
| [2](../../data/figure_data/current/figure2) | Synthetic and experimental stresses, frozen neural predictions, selected expressions, and trial deletions for six materials. The [silicone archive](../../data/figure_data/current/figure2/silicone_pysr) includes the primary PySR tree, the hall of fame, and nine search-sensitivity runs. The two consecutive squares in its raw tree are drawn as a single fourth power. |
| [3](../../data/figure_data/current/figure3) | Reanalysis of 245 clean runs on a 7 × 7 coefficient grid and 20 noisy runs under the initial-expression RMSE ceiling. The 6% analysis shares all 25 baseline candidates and stresses, including five clean runs already in the grid. The figure shows the clean baseline and the 0.5%, 1%, and 2% levels. The numerical records also cover the supplementary 5% level. |
| [4](../../data/figure_data/current/figure4) | The same five-term gel candidate, trial terms and refits at 2%, 15%, and 85%, and individual timing trials for energy and its invariant derivatives. |

## Sampling between panels B and C of Figure 2

Open symbols show input stresses and the lines in panel B show the neural
stress fits. For each material, we sample the trained network along its
calibration paths to obtain energy and nominal stress targets for PySR.
The orange curve illustrates the Arruda–Boyce model in uniaxial tension.
Its filled circles mark all 16 sampled states on that path.

The first loading block of [predictions.csv](../../data/figure_data/current/figure2/predictions.csv)
contains these states. The plot uses `stretch` and `nominal_stress_target`.
Each row also contains the corresponding `energy_target`. The label
“Energy and stress” above the arrow names the two targets supplied to PySR.
The number of samples per path varies by case.

## Recreate the figures

From the repository root, install NumPy, SymPy, and Matplotlib. Figure
rendering also needs LaTeX with AMS math, `bm` and Type 1 Computer Modern
support, plus `dvipng` for the PNG previews.

    python -m pip install -r requirements.txt
    python examples/discovery/fig_data_to_energy.py
    python examples/discovery/fig_mr_robustness_only.py
    python examples/discovery/fig_gel_tolerance.py

PDFs, PNGs, and their provenance JSON files are written under
`examples/discovery/output/`. The rendering workflow checks the neural-energy
calculation for the Arruda–Boyce fit, the algebra of the displayed silicone tree, and
the Mooney–Rivlin cohort statistics against the frozen records.

## Refit and validate

These commands replay the deletion diagnostics for vulcanized rubber, polymer
gel, and brain cortex, recompute the gel sensitivity results, and verify both
Mooney–Rivlin pruning tolerances from the same saved candidates and stresses.
Figure 2 regeneration also recomputes the silicone single-term deletion
trials from the 47 measured and reference rows. Both trial errors exceed the
fixed 2% ceiling, so the silicone law retains the original PySR coefficients.

    python examples/discovery/collect_data_to_energy_deletions.py
    python examples/discovery/replay_full_basis.py
    python examples/discovery/gel_pruning_tolerance.py
    python examples/discovery/replay_mr_noise.py

On x86-64 Linux, with GCC, binutils, and `lscpu`, build and validate the gel
benchmark kernels using the frozen tolerance study. The same command works via
Ubuntu 24.04 in WSL when invoked from Windows. Remove `--prepare-only` to run
the timing trials. Local measurements depend on the hardware and compiler.

    python examples/discovery/benchmark_gel_pruning.py --prepare-only

Figure 4B reports timings for the first and second invariant derivatives. The
benchmark does not include finite-element kinematics, assembly, or solver
overhead.

## Rerun the silicone search from frozen neural targets

The search uses the 96 bundled neural predictions. The primary run used
seed 42, 180 iterations, and a 16-node limit. The [archive](../../data/figure_data/current/figure2/silicone_pysr)
records the search settings and versions for all ten runs. It contains CSV
results and configuration records. The PySR environment for the primary
search used PySR 2.0.0a2, Julia 1.11.9, and SymbolicRegression.jl 2.0.0-alpha.9.
With a compatible Python and Julia environment, rerun the primary search with

    python examples/discovery/run_silicone_search.py --group original --seed 42

The command writes results under `examples/discovery/output/silicone_pysr/`.
All ten silicone runs reproduced the selected tree, loss and complete
hall-of-fame CSV in the reference PySR and Julia environment.

## Record provenance

The archived JSON manifests record source checksums and relative provenance
labels. The compressed Mooney–Rivlin paired summaries share a checksum for the
packaged 2% record, and `summary_integrity.json` records the hashes of the
original uncompressed study files. The run index and reuse audit identify all
265 records, including 45 reused clean runs.

The renderer uses the archived neural samples and the seed-42 PySR selection
listed above.

The four experimental inputs are attributed and documented in
[`data/README.md`](../../data/README.md).
