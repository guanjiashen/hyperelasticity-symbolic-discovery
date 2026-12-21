# Reproduction guide

Run commands from the repository root. For a quick numerical check, use
`python reproduce.py --verify`. To redraw the figures as well, use
`python reproduce.py --all`. Neither command downloads training data or
starts a finite-element solver. The calculations use full-precision inputs.

## Environment

| Workflow | Tested environment and dependencies |
| --- | --- |
| Archive verification and rendering, training, diagnostics | Ubuntu 24.04 x86-64 under WSL, Python 3.12.3, [requirements.txt](requirements.txt), TeX Live 2023 and GCC/GFortran 13.3. The PyTorch 2.11.0 reference wheel was the cu130 build. Weight inference ran on the CPU. |
| Rendering on Windows | Python 3.12.10, [requirements-figures-windows.txt](requirements-figures-windows.txt), TeX Live 2025. Run `python -m pip install -r requirements-figures-windows.txt` and `python reproduce.py --figures`. |
| Independent symbolic search | Separate Python 3.12 environment with [requirements-search.txt](requirements-search.txt), Julia 1.11.9, SymbolicRegression.jl 2.0.0-alpha.9 and Zygote for the stress loss. |

On Ubuntu use `python3.12-venv` for virtual environments. Install
`build-essential` and `gfortran` for the compiled material tests. The
unit-test log reports compiler-dependent skips when tools are missing.
For plots install `texlive-latex-extra`, `texlive-fonts-recommended`,
`texlive-science`, `cm-super-minimal` and `dvipng`. Ensure `latex` and
`dvipng` are on PATH. The Python files pin direct dependencies. The
compiler, TeX, Julia packages and solver installations are external.

For the Linux profile, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --all
```

Use a clean checkout. Each command verifies the lengths and SHA-256 hashes in
[MANIFEST.json](MANIFEST.json) before and after replay. The manifest excludes
itself. Run Python with assertions enabled. The command stops on a failed
check and prints the script name. It stages results in `build/`, then copies
successful outputs to `build/reproduction/` or a directory specified with
`--output`. Use a fresh destination to keep separate runs. The latest
`report.json` lists the scripts, versions and generated panels for that run.

## Outputs and checks

| Manuscript result | Output or calculation | Acceptance criterion |
| --- | --- | --- |
| Figure 2 | `fig_data_to_energy.pdf` and `discovery/` | The three added networks recover 288 energy and stress pairs exactly on the reference CPU. The six-material refit compares RMSEs with relative tolerance 1e-9 and absolute tolerance 1e-12. |
| Figures 3 and 4 | `fig3-mr-robustness.pdf` and `fig4-gel-pruning.pdf` | Both tolerances recover the archived decisions for 25 baseline runs. The gel models retain 4, 3 and 2 terms. |
| Figure 5 and SI | `comparison.csv`, `fig2_ab_impact_native_ab.pdf`, `fig4_native_impact_histories.pdf` and two SI panels | Compare 12 impact metrics with relative tolerance 1e-10 and absolute tolerance 1e-12. Peak force changes by +2.62% and −0.37% on the coarse and fine meshes. |
| Single-element checks | `mat127.json`, `moderate.json`, `strong.json` | Recompute six MAT_127 cases and both 1,000-state strain traces. Relative and absolute tolerances are 1e-9 and 1e-12. |
| Figure 6 and SI | `fig3_calculix_*`, `fig3_newton_*` and `si_calculix_two_term_mesh.pdf` | Interpolate the first 20 N crossing, recompute stretch RMSE at 28 covered observations for each case and compare 458 shared path positions. Recalculate local convergence orders from the two sets of perturbations. |
| Figure 7 and SI | `fig4-neural-symbolic-comparison.pdf`, `si-nn8-localization.pdf` and `plate_and_neural.json` | Check accepted steps, last force, seven curvature counts and six tangent spectra. Recompute six NN8/SR median ratios and the 16 architecture medians from raw trials. |
| Material implementation | `generated/` and unit-test log | Compare both regenerated Fortran files line by line, allowing platform line endings. |

[check_results.py](final_manuscript/check_results.py) uses relative tolerance
1e-9 and absolute tolerance 1e-10 for the full-precision plate and timing
targets. Explicit tolerances account for rounded NN8 force and curvature
values and eigenvalue computations. [VERIFICATION.md](VERIFICATION.md)
lists the reference values. The two mesh plots independently project
stretches from the selected nodal states and check every covered point.
The archive contains summaries for the failed increment. Rebuilding its
trial states and matrices requires the native run below.

Some PDF names retain earlier internal numbering. The table gives the
current correspondence. Figure 1 is conceptual. The entry point produces
the quantitative panels and excludes manuscript page layout, schematic
assembly, photographs and the standalone SI geometry illustration.

### Publication labels

The SI golf plots use a separate Computer Modern typesetting step. Install
the optional packages, `pdflatex` with TikZ and standalone, and Poppler
utilities (`pdftotext` and `pdftoppm`). Then run

```sh
python -m pip install -r requirements-si-labels.txt
python reproduce.py --figures --publication-fonts
```

This retains the two original Matplotlib PDFs and adds
`native-ab-si-histories.pdf` and `native-ab-si-sequence.pdf`. The script
checks the page dimensions, extracted labels and the rasterized graphics
with labels removed. It uses the two regenerated PDFs as inputs. PDF bytes,
fonts and antialiasing can vary between platforms.

## Recompute Figures 6 and 7 with CalculiX

Follow [the native build instructions](src/calculix/README.md) to obtain
CalculiX 2.23 and build `ccx_2.23.o` and `ccx_2.23.a` with SPOOLES and
ARPACK. Set `CCX_CORE` to that build's `ccx_2.23/src` directory. Use Bash
with the Linux Python environment. Choose new work directories for each
run. Retain the native files until the diagnostics are complete.

```sh
set -e
export CCX_CORE
export PLATE_WORK="$PWD/build/plate"
export NEURAL_WORK="$PWD/build/neural"
export OPENBLAS_NUM_THREADS=1
s=final_manuscript/specimen
n=final_manuscript/neural_comparison

python "$s/plate.py" --core "$CCX_CORE" --work "$PLATE_WORK"
for case in coarse fine half_step slower collect
do
    python "$s/analyze_plate.py" --work "$PLATE_WORK" --case "$case"
done
python "$s/plot_plate.py" --source "$PLATE_WORK/results" --output "$PLATE_WORK/figures"
python "$s/checks/material.py" --work "$PLATE_WORK"
python "$s/checks/check_newton.py" --core "$CCX_CORE" --work "$PLATE_WORK"

python "$n/fe.py" NN8
python "$n/fe.py" NN4x2
python "$n/replay.py" --core "$CCX_CORE"
python "$n/run_benchmark.py" --protocol evaluation --energy pysr \
  --output "$PLATE_WORK/timing_evaluation" --validate-only
python "$n/stability.py" accepted
python "$n/stability.py" trial
python "$n/stability.py" matrix
python "$s/checks/curvature.py" --work "$PLATE_WORK" \
  --neural-states "$NEURAL_WORK/NN8/accepted_states.bin"
python final_manuscript/check_results.py --plate-work "$PLATE_WORK" \
  --neural-work "$NEURAL_WORK" --output "$PLATE_WORK/checked.json"
```

NN8 is expected to stop after 126 accepted increments. Its driver records
the exit status, then postprocesses the accepted states. The replay
instruments a separate solver copy, checks the original status, convergence
and data files byte for byte and records the attempted update matrices.
The diagnostic build assumes the supplied CalculiX 2.23 SPOOLES interface
and four-byte integers. To use another copy of the validated material
library set `COMPARISON_LIBRARY` for `stability.py` and pass `--library` to
`curvature.py`. New raw solver histories stay in the two work directories.

The final command compares the fresh plate, neural and failure results
with the archive. It checks the **archived** timing medians and Newton
orders. The fresh Newton trace summary is
`$PLATE_WORK/newton/newton_summary.json`. For new timing trials, run
`python final_manuscript/specimen/checks/timing.py --work build/fresh-timing`
in an unused directory. This compiles and measures both protocols.
Absolute times depend on hardware and system load.

## Impact and single-element solvers

[The golf comparison](examples/golf_ball_cross_solver/README.md) describes
the two meshes, solver decks and history extraction. Running a fresh
reference calculation requires separately licensed double-precision LS-DYNA
SMP R11.2. The archived history replay needs no solver or license.

For the OpenRadioss accumulated-strain check, set `OPENRADIOSS_ROOT` to a
Linux build with the user-library SDK, starter and engine. The reference
build was dated 2025-12-11. The scripts use `Ismstr=4`.

```sh
s=final_manuscript/nonproportional_strain
export STRAIN_WORK="$PWD/build/nonproportional_strain"
bash "$s/library/build.sh"
bash "$s/run_case.sh" moderate strong
python "$s/analyze_trace.py" --case "$STRAIN_WORK/moderate"
python "$s/analyze_trace.py" --case "$STRAIN_WORK/strong"
```

## Training and symbolic search

See [training](src/nn_invariant/README.md), [the six network records](data/training_records/)
and [the search protocol](examples/discovery/README.md). Set
`NN_INVARIANT_OUTPUT_DIR` for both training and export. Set `PYSR_PYTHON`
and `FFNN_PYTHON` to absolute executable paths if separating the two
environments. The frozen-target search can run independently.

```sh
python3.12 -m venv build/search-env
build/search-env/bin/python -m pip install -r requirements-search.txt
build/search-env/bin/python examples/discovery/run_silicone_search.py --group original --seed 42
```

Julia needs access to the corresponding packages. Allow for the initial
Julia installation and compilation. Compare new fits by stress error and
retained support. Random initialization and search can change the result.
Original splits, initialization and stopping logs are unavailable for the
rubber, gel and brain fits. Their final weights and sampled outputs are
included. In the historical JSON records, `$NN_INVARIANT_OUTPUT_DIR` and
`$PLATE_WORK` stand for the original output directories. These strings
describe provenance and are not required paths.
