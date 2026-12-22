# Reproduction guide

Run commands from the repository root. For a quick numerical check, use
`python reproduce.py --verify`. To redraw the figures as well, use
`python reproduce.py --all`. Neither command downloads training data or
starts a finite-element solver. The calculations use full-precision inputs.

## Environment

| Workflow | Tested environment and dependencies |
| --- | --- |
| Archive verification and rendering, training, diagnostics | Ubuntu 24.04 x86-64 under WSL, Python 3.12.3, [requirements.txt](requirements.txt), TeX Live 2023 and GCC/GFortran 13.3. The PyTorch 2.11.0 reference wheel was the cu130 build. Training and inference ran on the CPU. |
| Rendering on Windows | Python 3.12.10, [requirements-figures-windows.txt](requirements-figures-windows.txt), TeX Live 2025. Run `python -m pip install -r requirements-figures-windows.txt` and `python reproduce.py --figures`. |
| Independent symbolic search | Separate Python 3.12 environment with [requirements-search.txt](requirements-search.txt), Julia 1.11.9, SymbolicRegression.jl 2.0.0-alpha.9 and Zygote for the stress loss. |

On Ubuntu use `python3.12-venv` for virtual environments. Install
`build-essential` and `gfortran` for `--verify` and `--all`. The SI S4
gradient check compiles standalone Fortran routines without a solver SDK.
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
| Figure 2 | `fig_data_to_energy.pdf` and `discovery/` | All six checkpoints and 480 neural samples match exactly on the reference CPU. The six-material refit compares RMSEs with relative tolerance 1e-9 and absolute tolerance 1e-12. |
| Figures 3 and 4 | `fig3-mr-robustness.pdf` and `fig4-gel-pruning.pdf` | All 265 refits and the 25 additional tolerance checks reproduce the published supports. The gel models retain 4, 3 and 2 terms. |
| Figure 5 and SI | `comparison.csv`, `fig2_ab_impact_native_ab.pdf`, `fig4_native_impact_histories.pdf` and two SI panels | Compare 12 impact metrics with relative tolerance 1e-10 and absolute tolerance 1e-12. Peak force changes by +2.62% and −0.37% on the coarse and fine meshes. |
| Single-element checks | `mat127.json`, `moderate.json`, `strong.json`, `strong10.json` | Recompute six MAT_127 cases, two EPS histories and the FPS control (1,000 states each). Relative and absolute tolerances are 1e-9 and 1e-12. |
| [Golf gradients, SI S4](examples/golf_ball_cross_solver#independent-invariant-gradients-si-s4) | `golf_gradients.json` | Compile four invariant gradients and compare each at 128 states against independent 80-digit derivatives. Scaled errors must be below 3e-12. |
| Figure 6 and SI | `fig3_calculix_*`, `fig3_newton_*` and `si_calculix_two_term_mesh.pdf` | Interpolate the first 20 N crossing, recompute stretch RMSE at 28 covered observations for each case and compare 458 shared path positions. Recalculate local convergence orders from the two sets of perturbations. |
| Figure 7 and SI | `fig4-neural-symbolic-comparison.pdf`, `si-nn8-localization.pdf` and `plate_and_neural.json` | Check accepted steps, last force, seven curvature counts and six tangent spectra. Recompute six NN8/SR median ratios and the 16 architecture medians from raw trials. |
| Material implementation | `generated/` and unit-test log | Compare both regenerated Fortran files line by line, allowing platform line endings. |

[check_results.py](final_manuscript/check_results.py) uses relative tolerance
1e-9 and absolute tolerance 1e-10 for the full-precision plate and timing
targets. Explicit tolerances account for rounded NN8 force and curvature
values and eigenvalue computations. [VERIFICATION.md](VERIFICATION.md)
lists the reference values. The two mesh plots independently project
stretches from the selected nodal states and check every covered point.
For the last accepted NN8 state, the check independently reconstructs total
symbolic energy from all 5,924 rows of `accepted_points.csv` and the
[full-precision model](final_manuscript/source/pysr_primary.json). The
range must agree with both [the SR scan](final_manuscript/specimen/checks/curvature.json)
and [the neural comparison](final_manuscript/neural_comparison/diagnostics/accepted.json)
(relative tolerance 1e-9, absolute tolerance 1e-12 MPa). The bulk modulus
in the scan must match the model. The native workflow below also checks
fresh `curvature.json` and neural diagnostics against the archive.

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

The [golf-ball example](examples/golf_ball_cross_solver/) uses four
independent solves. Set `OPENRADIOSS_ROOT` to the Linux build with its
user-library SDK and converters (2025-12-11). Set `LS_DYNA_SMP` to the
absolute path of a licensed LS-DYNA R11.2.0 double-precision SMP executable
or a site launcher that accepts the same arguments. Configure licensing
through your installation. The reference installation used a Linux
pseudo-terminal in an isolated process namespace. Use a fresh working
directory. On different solver hosts, transfer `ls/` or `rad/` under
the same work root for postprocessing.

```sh
w="$PWD/build/impact"
g=examples/golf_ball_cross_solver/run_impact.py
taskset -c 0-3 python "$g" radioss --work "$w"
python "$g" lsdyna --work "$w"
python "$g" extract-sr --work "$w"
python3.12 -m venv build/fields-env
build/fields-env/bin/python -m pip install lasso-python==2.0.4 numpy==2.5.5
build/fields-env/bin/python "$g" extract-ab --work "$w"
python "$g" compare --work "$w"
```

The OpenRadioss run builds the material library and uses four threads.
Adjust CPU affinity to available cores. LS-DYNA runs with `memory=80m ncpu=8`.
Each solve or extraction accepts `--mesh coarse` or `--mesh fine`.
The comparison requires both meshes. It checks deck digests, time
histories, diameters, mesh connectivity and five section frames per solve.
It writes `checked/checks.json` and `checked/comparison.csv`. The
[rerun evidence](data/reproduction/impact/) includes the numerical
histories and the differences for all compared fields.

For the six MAT_127 elements, use the same licensed solver with one thread.

```sh
e=examples/lsdyna_mat127_single_element_20261218
mkdir -p build/mat127
cp "$e/mat127_single_element.k" build/mat127/
(cd build/mat127 && "$LS_DYNA_SMP" i=mat127_single_element.k ncpu=1)
python "$e/analyze.py" --run-dir build/mat127 --output build/mat127/result.json
python -c 'import json,sys; assert json.load(open(sys.argv[1])) == json.load(open(sys.argv[2]))' \
    build/mat127/result.json "$e/analysis.json"
```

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

To check the archived `Ismstr=10` control in Table S5, run:

```sh
s=final_manuscript/nonproportional_strain
python "$s/analyze_trace.py" --case "$s/f_based/strong10" --fps
```

This checks all nine FPS components against the prescribed deformation
gradient (maximum absolute difference at most 1e-12) and compares Cauchy
stress on the same strong loading path. EPS is not a strain reference in
this control. The impact decks continue to use `Ismstr=4`.

## Training and symbolic search

### Neural fits

Use the Linux environment above on CPU. Write each experiment to a new
directory. The first command fits the six Figure 2 networks. The second
repeats all 12 initializations for the Arruda–Boyce selection.

```sh
d=examples/discovery
python "$d/train_materials.py" --output build/fits
python "$d/train_materials.py" --case arruda_boyce --ab-starts --output build/starts
python "$d/check_training.py" --training build/fits --ab-starts build/starts/arruda_boyce
```

Each mode is split independently with seed 42. The training set takes
70% and the remainder is split equally between validation and test.
Indices in `training.json` are zero-based and include the added
reference row. `losses.csv` uses one-based outer steps. L-BFGS returns
the loss at the start of the step. Validation follows the update and
the earliest minimum selects the checkpoint. The 12-start comparison
uses the final training loss for selection, the final validation loss
for the historical `val` column and the selected checkpoint for testing.

The check reconstructs the initial parameters and splits, reevaluates
validation and test losses, and compares all four tensors to the
[published checkpoints](data/training_records/). It then evaluates the
neural laws and their derivatives on the original loading coordinates,
including reference-energy subtraction. The resulting 480 states define
the Figure 2 input CSVs for the subsequent searches.

### PySR searches

Install Julia 1.11.9 on PATH. Run the following in a fresh shell from
the repository root, with the main Python environment active. The
[Julia projects](examples/discovery/julia/) pin the search environment
and Zygote 0.7.11. Fetch the matching SymbolicRegression.jl source tag
in the relative location specified by the Julia manifest. The Python
package and the two Julia projects are installed separately.

```sh
python3.12 -m venv build/search-env
sr=build/search-env/bin/python
"$sr" -m pip install -r requirements-search.txt
j="$PWD/build/julia"
cp -r examples/discovery/julia "$j"
curl --fail -LsS https://codeload.github.com/MilesCranmer/SymbolicRegression.jl/tar.gz/refs/tags/v2.0.0-alpha.9 \
    -o "$j/backend.tar.gz"
mkdir "$j/SymbolicRegression.jl"
tar -xzf "$j/backend.tar.gz" --strip-components=1 -C "$j/SymbolicRegression.jl"
export PYTHON_JULIACALL_EXE="$(command -v julia)" PYTHON_JULIACALL_PROJECT="$j/search"
export JULIA_LOAD_PATH="@:$j/zygote:@stdlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
for project in "$j/zygote" "$j/search"
do
    julia --project="$project" -e 'using Pkg; Pkg.instantiate(;allow_autoprecomp=false)'
done
```

Run each group with fresh output paths. The silicone and grid drivers
resume completed selections if pointed at existing folders. Workers
parallelize independent searches. Each estimator uses a serial search.

```sh
d=examples/discovery
b="$PWD/build/search"
"$sr" "$d/search_materials.py" --output "$b/materials"
"$sr" "$d/run_silicone_search.py" --workers 2 --output "$b/silicone"
"$sr" "$d/search_mr_grid.py" --workers 6 --output "$b/mr"
python "$d/check_searches.py" --work "$b" --output "$b/searches.json.gz"
python "$d/replay_mr_noise.py" --searches "$b/searches.json.gz"
```

Each run produces `selection.json` and `hof.csv`. The search check
reconstructs the reference shift for the five non-silicone materials,
compares the ten silicone frontiers, and checks every grid selection
and candidate table. The grid uses 245 clean and 20 noisy neural
exports in `figure3/search_inputs.json.gz`. A worker reuses the compiled
loss on the common grid and replaces every stress target before fitting
a new estimator. For the original grid frontiers, `frontier_sha256.json`
hashes compact JSON arrays of the CSV strings in row order, using
complexity, loss, equation, score and SymPy expression. The refit step
uses 49 clean stress tables and the baseline noise data. The 6% tolerance
reuses 25 of the fitted searches. Figure 4 likewise varies the pruning
threshold on one gel candidate.

For a quick check of the bundled results, run `python reproduce.py --verify`.
[VERIFICATION.md](VERIFICATION.md) records the reference environment,
comparison rules and observed differences.
