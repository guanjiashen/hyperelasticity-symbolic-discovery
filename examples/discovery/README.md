# Constitutive discovery and pruning (Figures 2–4)

The current manuscript's plotting inputs are in
[`data/figure_data/current`](../../data/figure_data/current). These examples
start from saved neural predictions and symbolic candidates. Training and
symbolic search are separate workflows under [`src/nn_invariant`](../../src/nn_invariant).

| Figure | Frozen records |
| --- | --- |
| [2](../../data/figure_data/current/figure2) | Synthetic stresses, experimental stress samples, neural predictions, symbolic candidates, trial deletions, and refitted energies for six materials. The silicone files include the selected two-term Laurent law and the neural-target search used to identify its support. |
| [3](../../data/figure_data/current/figure3) | The compressed original study contains 245 clean runs on a 7 × 7 coefficient grid and 20 additional noisy runs. The 6% reanalysis contains the same 25 baseline runs, including five clean runs already in the grid. The figure shows the clean baseline and the 0.5%, 1%, and 2% levels. The compressed CSV contains the input stresses for all 25 baseline runs. |
| [4](../../data/figure_data/current/figure4) | The same five-term gel candidate, trial terms and refits at 2%, 15%, and 85%, and individual timing trials for energy and its invariant derivatives. |

## Recreate the figures

From the repository root, install NumPy, SymPy, and Matplotlib. Figure
rendering also needs LaTeX with AMS math, `bm` and Type 1 Computer Modern
support, plus `dvipng` for the PNG previews.

    python -m pip install numpy sympy matplotlib
    python examples/discovery/fig_data_to_energy.py
    python examples/discovery/fig_mr_robustness_only.py
    python examples/discovery/fig_gel_tolerance.py

PDFs, PNGs, and their provenance JSON files are written under
`examples/discovery/output/`. The rendering workflow checks the neural-energy
calculation for the Arruda–Boyce fit, the silicone Laurent coefficients, and
the Mooney–Rivlin cohort statistics against the frozen records.

## Refit and validate

These commands replay the deletion diagnostics for vulcanized rubber, polymer
gel, and brain cortex, recompute the gel sensitivity results, and verify both
Mooney–Rivlin pruning tolerances from the same saved candidate and stresses.

    python examples/discovery/collect_data_to_energy_deletions.py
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

## Record provenance

The archived JSON manifests retain source paths and checksums from the study
workspace. The files are grouped by figure here, and private absolute source
paths are replaced with relative provenance labels. The compressed
Mooney–Rivlin summaries keep the original summary checksum as provenance and
link the paired reanalysis to the packaged summary. The data in these records
and the recorded fit and timing values come from the frozen study.

The four experimental inputs are attributed and documented in
[`data/README.md`](../../data/README.md).
