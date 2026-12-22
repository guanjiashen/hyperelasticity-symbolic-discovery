# Verification record

The final revision uses the logarithmic volumetric energy and the retained
two-term law with `G0 = 0.365160 MPa` and `K = 36.3943 MPa` (assumed
`nu = 0.495`).

## SI S4 archive correction (v1.0.0)

An earlier standalone curvature summary used an outdated bulk modulus.
Re-evaluating the same 5,924 last-accepted NN8 deformation states with
`K = 36.3943223324938 MPa` gives the symbolic law's **total** energy density
range `3.5625e-5` to `0.7489 MPa`. The state and material-library digests
are unchanged. Both curvature summaries agree; the minimum sampled SR
curvature remains `0.2355 MPa` with zero negative points. This correction
does not change the failed-increment data in Figure S5.

The [four-law gradient replay](examples/golf_ball_cross_solver#independent-invariant-gradients-si-s4)
reproduced the four archived error maxima over 512 states. The three
single-element traces in Table S5 give peak component stress differences
of `0.0647`, `0.5102` and `1.6459e-10 MPa` (moderate EPS, strong EPS,
strong FPS, respectively). Both checks run in `--verify` and `--all`.

## Tested workflows

The [reproduction guide](REPRODUCING.md) gives the exact commands and
tolerances. Archive checks ran from a clean copy containing only tracked
files. No original development directories were added to the import path.

| Test | Observed result |
| --- | --- |
| `python reproduce.py --all` on Ubuntu 24.04 | Both archive workflows completed. All nine SymPy parser, generation and compiled tests passed. |
| Windows figure replay with publication labels | The 14 corresponding result PDFs rendered identically to the manuscript panels at 180 dpi. The optional step preserves 20 sequence labels and 49 history labels. This comparison used the local manuscript references and is separate from the automated PDF checks. |
| CalculiX 2.23 rerun | All four plate and both neural histories matched the released CSVs byte for byte. The two local Newton tests reproduced the published summary. Instrumented replay reproduced the native NN8 status, convergence and data files. |
| Directional and matrix diagnostics | The last accepted state, all seven material passes and six effective Newton matrices recovered the negative counts below. The sampled directions are a finite check of the tested states. |
| Compiled timing protocols | Validated the 39-model evaluation build and the 51-model architecture build against the frozen implementation and numerical derivatives. Plot values come from the archived trials. No new wall times were substituted. |
| OpenRadioss single element | Rebuilt the user library, reran moderate and strong stretch–shear loading, and compared each 1,000-state trace with its reference. |
| Training and sampling | Six independent CPU fits recovered every parameter exactly. The 12 Arruda–Boyce starts again selected seed 8. All 480 reference states matched. |
| PySR | All 280 selections reproduced. The 265 grid frontiers and ten silicone frontiers also matched. The recorded tables contain 3,055 rows in total. |
| Impact | Both mesh resolutions completed in OpenRadioss and LS-DYNA. The four time histories and all 12 signed comparisons passed. |
| LS-DYNA MAT_127 | All six independent elements completed in one job. The extracted stresses and energies reproduce the original JSON values exactly. |

## Independent reruns on 2026-12-21

The [rerun collection](data/reproduction/) is separate from the published
reference files. Its training histories come from new fits. The settings
were reconstructed from the training code, documented settings, loss plots
and saved parameters. Exact checkpoint recovery establishes agreement at
selection. It does not establish the time or every intermediate step of
the earlier fits.

### Discovery

The reference runs used Python 3.12.3, CPU PyTorch 2.11.0+cu130 and
NumPy 2.4.4 for training. The selected outer steps were 4, 11, 23, 14,
22 and 11 for Mooney–Rivlin, Arruda–Boyce, vulcanized rubber, silicone,
gel and cortex respectively. All 12 starts matched the train, validation
and test columns of the six-decimal seed table. The Figure 2 sampling
check includes principal stretches, both invariants, energy, nominal
stress and the two chain-rule factors.

All searches used PySR 2.0.0a2, Julia 1.11.9, SymbolicRegression.jl
2.0.0-alpha.9 and Zygote 0.7.11. An additional Mooney–Rivlin primary
search in a clean Python environment using the PyPI wheel and the
upstream Julia source tag reproduced the same candidate CSV byte for
byte. The six primary fits use the checkpoint-verified samples.
The 265 grid searches use the original per-run neural exports.

| Group | Test performed |
| --- | --- |
| Five non-silicone primary searches | Exact agreement with the manuscript expressions after the reference shift. Each selected tree, loss and complexity was checked against its new candidate table. |
| Silicone, five seeds at two budgets | Exact selected expressions, trees, complexities and losses. All ten candidate CSVs matched byte for byte. |
| Mooney–Rivlin grid | 245 clean and 20 noisy selections matched the unshifted expressions exactly. All 265 ordered candidate lists matched the historical values in five columns. |
| Stress refits | Starting from the new selections, 265 refits at 2% and 25 additional refits at 6% retained the same terms. RMSE tolerances were 1e-10 relative and 1e-12 absolute. Coefficient tolerances were 1e-9 and 1e-12. |

### Impact

Both OpenRadioss simulations ran 40,002 cycles with four threads and
both LS-DYNA R11.2.0 double-precision SMP simulations ran 40,000 cycles
with eight threads. The single-thread MAT_127 job ran 7,364 cycles.
The [field comparison](data/reproduction/impact/checks.json) records
deck hashes and maximum absolute differences. The [comparison table](data/reproduction/impact/comparison.csv)
was recomputed from fresh outputs.

| Solver | Peak force, coarse / fine (N) | Per-mesh comparison with its own reference |
| --- | --- | --- |
| OpenRadioss | 20058.5 / 20352.0 | Both raw CSV hashes matched. All 1,000 history rows, 41 diameters and five section frames matched exactly on each mesh. |
| LS-DYNA | 19546.2 / 20428.2 | All 1,001 history rows matched exactly. Over both meshes the 42 diameters per mesh differed by at most 1.71e-13 mm. The largest point and von Mises differences across five frames per mesh were 2.14e-13 mm and 1.11e-11 MPa. |

OpenRadioss diameter tables use a nominal 0.025 ms output interval.
Actual VTK timestamps can differ by one 25 ns integration step. The
comparison allows this offset only for the diameter table timestamps.
Frame comparisons use the actual times. Histories and fields use
absolute and relative tolerances of 1e-8 and 1e-9. The 12 comparison
rows use 1e-9 for both. Differences between solvers in the manuscript
are distinct from these within-solver repeatability checks.

## Reference values

- [Figures 2–4](examples/discovery). The Figure 2–4 source data and refit
  archives are under [data/figure_data/current](data/figure_data/current).
  The three figures were regenerated from these records. The Figure 2
  renderer checks all 16 sampled Arruda–Boyce uniaxial tension stresses
  against the network reconstructed from the archived weights. It also
  checks the energy targets along all three Arruda–Boyce loading paths.
  Independent stress replays reproduce the reference, full-refit, and
  retained errors for all six materials, the pruning sensitivity, and the
  gel sweep.
- [Figure 5 and Figures S2–S3](examples/golf_ball_cross_solver). The
  primary logarithmic OpenRadioss histories and the archived LS-DYNA
  Arruda–Boyce reference are in `results/`. The six signed comparisons on
  each mesh are in [results/comparison.csv](examples/golf_ball_cross_solver/results/comparison.csv).
  The peak-force differences are +2.62% (coarse) and -0.37% (fine).
- [Figure 6 and Figure S4](final_manuscript/specimen). The final CalculiX
  run reached 57.6878 mm at 20 N (`0.68%` above 57.3 mm), with path RMSE
  0.075925. The fine mesh gave 59.4847 mm and 0.085448. The normalized
  half-step force-history RMSE was 0.03299% and the 20 N path RMSE was
  6.4697e-5. The doubled-ramp check gave 57.6456 mm and 0.075589. The
  independent material check reproduced stress and tangent components with
  maximum differences 1.4655e-14 and 5.6843e-14 MPa, and the local Newton checks
  retained second-order convergence.
- [Figure 7 and Figure S5](final_manuscript/neural_comparison). NN8 reached
  15.8061 N at 0.1134 s and failed in the increment targeting 0.1143 s. Its
  last accepted state had no negative sampled-curvature points (NN8 minimum
  0.1153 MPa; symbolic minimum 0.2355 MPa). Six of seven material passes in
  the failed increment contained negative-curvature points. The effective
  tangent had negative eigenvalues in updates 2, 3 and 6 of six; update 6
  had two. NN4x2 completed all increments with path RMSE 0.065566. The final
  common-state timing comparison gave an NN8/SR median ratio of 1.90–2.01;
  the architecture sweep gave 0.2483–55.40 microseconds, about 1.9–417 times
  the symbolic reference (0.13285 microseconds).
- [R11.2 MAT_127 single-element check](examples/lsdyna_mat127_single_element_20261218).
  The executable followed `K*(J - 1 - log(J))` over the tested J range.
- [Final code-generation source](final_manuscript/source). The final
  two-term configuration and generated kernel are provided together with
  the final specimen and neural-comparison data.
- [Nonproportional strain check](final_manuscript/nonproportional_strain).
  Under the final impact setting `Ismstr=4`, the solver-supplied total
  strain matches the exact left logarithmic strain to within
  \(2.4832\times10^{-4}\) at maximum left strain \(0.104\) and
  \(6.4440\times10^{-3}\) at maximum left strain \(0.307\). The corresponding
  maximum stress differences are \(0.0647\) and \(0.5102\) MPa. An
  `Ismstr=10` deformation-gradient variant matches the exact stress to
  \(1.6459\times10^{-10}\) MPa; the reported impact results use the final
  `Ismstr=4` interface.
- [Final training records](data/training_records). The original checkpoints
  for vulcanized rubber, polymer gel and brain cortex reproduce all 288
  archived energy and nominal stress pairs exactly on the reference CPU
  environment. The [verification script](examples/discovery/verify_nn_weights.py)
  also checks every text weight and bias against the corresponding tensor.
  A separate run of `evaluate_energy_loadcases` from the archived loading
  coordinates reproduced the invariants, reference shifts and targets.

The current timing results concern complete material-point evaluation, as
stated in the timing record. Sampled curvature and Newton diagnostics
characterize the tested states.
