# Verification record

The final revision uses the logarithmic volumetric energy and the retained
two-term law with `G0 = 0.365160 MPa` and `K = 36.3943 MPa` (assumed
`nu = 0.495`).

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
| Training and sampling | A one-epoch Meunier smoke test exported a checkpoint and 243 load-case samples. This test checks the interface and does not reproduce the published fit. |

The submission checks used archived histories for the full ball-impact
comparison and the LS-DYNA single-element check. They did not rerun
LS-DYNA, full ball impact, the original training campaigns or the PySR
search ensemble. The guide distinguishes archive replay from fresh runs.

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
  6.47e-5. The doubled-ramp check gave 57.6456 mm and 0.075589. The
  independent material check reproduced stress and tangent components with
  maximum differences 1.47e-14 and 5.68e-14 MPa, and the local Newton checks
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
  \(2.48\times10^{-4}\) at maximum left strain \(0.104\) and
  \(6.44\times10^{-3}\) at maximum left strain \(0.307\). The corresponding
  maximum stress differences are \(0.065\) and \(0.51\) MPa. An
  `Ismstr=10` deformation-gradient variant matches the exact stress to
  \(1.6\times10^{-10}\) MPa; the reported impact results use the final
  `Ismstr=4` interface.
- [Final training records](data/training_records). The original checkpoints
  for vulcanized rubber, polymer gel and brain cortex reproduce all 288
  archived energy and nominal stress pairs exactly on the reference CPU
  environment. The [verification script](examples/discovery/verify_nn_weights.py)
  also checks every text weight and bias against the corresponding tensor.
  A separate run of `evaluate_energy_loadcases` from the archived loading
  coordinates reproduced the invariants, reference shifts and targets.
  These checks evaluate the trained networks. The original data splits,
  initialization and stopping records for these three fits remain unavailable.

The current timing results concern complete material-point evaluation, as
stated in the timing record. Sampled curvature and Newton diagnostics
characterize the tested states.
