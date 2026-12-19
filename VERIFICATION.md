# Verification record

## Final PNAS revision

The final revision uses the logarithmic volumetric energy and the retained
two-term law with `G0 = 0.365160 MPa` and `K = 36.3943 MPa` (assumed
`nu = 0.495`). Final artifacts are in
[final_manuscript](final_manuscript).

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
  last accepted state had no negative sampled-curvature points (NN8
  minimum 0.1153 MPa; symbolic minimum 0.2355 MPa). Six of seven material
  passes in the failed increment contained negative-curvature points. The
  effective tangent had negative eigenvalues in updates 2, 3 and 6 of six;
  update 6 had two. NN4x2 completed all increments with path RMSE 0.065566.
  The final common-state timing comparison gave an NN8/SR median ratio of
  1.90–2.01; the architecture sweep gave 0.2483–55.40 microseconds, about
  1.9–417 times the symbolic reference (0.13285 microseconds).
- [R11.2 MAT_127 single-element check](examples/lsdyna_mat127_single_element_20261218).
  The executable followed `K*(J - 1 - log(J))` over the tested J range.
  The archived check records the comparison with the printed manual form.
- Final code-generation sources and the final generated kernel are in
  [final_manuscript/source](final_manuscript/source).

## Preceding R3 package

The examples in this section document the preceding R3 package. They are
retained for history and are superseded by the final artifacts above for the
final manuscript.

- [Figures 2–4](examples/discovery). The three regenerated figure PNGs
  matched the current manuscript pixel for pixel. Independent stress
  replays reproduced the SI Table S3 reference, full-refit, and retained
  errors for all six cases, the two pruning tolerances on all 25 shared
  Mooney–Rivlin candidates, and the gel tolerance sweep. A fresh seed-42
  PySR search under WSL reproduced the selected tree, its loss, and the
  full hall-of-fame CSV exactly. It started from the bundled neural
  predictions.
- [Figure 5 and Figures S2–S3](examples/golf_ball_cross_solver). The
  prepare-only runner reproduced the archived quadratic OpenRadioss input
  hashes for both meshes. A fresh shortened coarse-mesh run exercised
  generated-library compilation, Starter, Engine, and history extraction.
  All 12 signed comparisons against the archived LS-DYNA reference matched
  the stored results. Peak force differed by +3.204203% on the coarse mesh
  and +0.412665% on the fine mesh. The four regenerated impact panels
  matched the archived manuscript panels.
- [Figure 6 and Figure S4](examples/calculix_perforated). A fresh native
  CalculiX run linked the primary PySR law with the quadratic volumetric
  potential and completed 200 coarse-mesh increments. Postprocessing
  reproduced 57.8027 mm at 20 N and a path-stretch RMSE of 0.0764 at 28
  positions. The archive supplies the fine-mesh, half-step and doubled-ramp
  controls. The material-point checks compare the compiled stress and
  consistent tangent with independent derivatives. The Newton records
  describe local convergence at two selected increments.
- [Figure 7 and Figure S5](examples/neural_symbolic_comparison). Fresh WSL
  jobs reran all three material configurations through the same archived
  quadratic-PySR CalculiX executable. The symbolic law and NN4x2 finished
  200 increments. NN8 reached 15.77518 N at 0.1134 s and stopped during
  increment 127. The archive reports independently checked curvature
  witnesses and the effective-tangent modes at the failed increment. A
  fresh complete-material-kernel evaluation benchmark passed numerical
  validation. The archived median timings give an NN8/SR ratio of
  1.827–2.509 across six evaluation workloads.
- Eleven OpenRadioss code-generation, bundle and timing-parser tests
  passed under Linux/WSL.

The current timing results concern either invariant derivatives or an
entire material-point call, as stated in each example. The archived
wall times describe their specific solver configurations. Sampled
curvature and Newton diagnostics characterize the tested states.

## Historical OpenRadioss examples

The results below belong to the
[earlier immutable companion snapshot](https://github.com/guanjiashen/hyperelasticity-symbolic-discovery/tree/dd5de64f1f155ec46583bf78da17bc4641b9aa99).
They document the original OpenRadioss-only comparisons and their model
configurations.

### Generated constitutive implementation

Eleven unittest cases passed on Linux/WSL, including actual C/Fortran
compilation, independent high-precision differentiation, concurrent calls,
parser rejection, reproducible output, safe regeneration, multi-material
gradients, rejection of an SDK stub after a compiler error, and phase-timer
parsing with and without contact columns.

Five general expression classes were checked at 140 states each in both
languages against independent 80-digit energies. The maximum error scaled
by max(1, abs(reference)) was 4.439095720608245e-16.
All six frozen FE energies were additionally checked at 128 states each
through their actual compiled material libraries. The largest scaled gradient
error was 2.220446049250313e-16.

Fresh public-entrypoint smoke runs for the perforated specimen and two-material
golf ball terminated normally. An independent exponential/logarithmic material
also terminated normally. Four negative controls rejected wrong-model metadata
and cross-model restarts in both single- and multi-material libraries.
Detailed results and compiler versions are in
`examples/sympy_codegen/results/`.

### Complete perforated-specimen reruns

Both the two-term and five-term energies were regenerated with SymPy, compiled,
initialized with new matching Starter restarts, and run to 0.180 s on both
meshes. All four terminated normally, preserving geometry, boundary conditions,
loading and automatic stable-step control without mass scaling. At the selected
saved states all reconstructed element volume ratios are positive.

| Model | Coarse path RMSE | Fine path RMSE | Coarse estimated 20 N RMSE | Fine estimated 20 N RMSE |
| --- | ---: | ---: | ---: | ---: |
| two_term | 0.06315348 | 0.08511714 | 0.06319495 | 0.08986346 |
| five_term | 0.04816160 | 0.06394542 | 0.04872011 | 0.06669562 |

All comparisons use the same 28 supported experimental positions. Sampling
never crosses holes. The force-interpolated values are load-matching estimates.
Native logs, histories, selected/adjacent fields (gzip-compressed), input cards,
pointwise errors, path profiles and signed-J checks are under
`examples/perforated_specimen/results/`.

### Complete golf-ball reruns and timings

AB and SR each use a generated two-material library for core and cover.
Twelve full 1 ms simulations cover both meshes in three serial paired rounds
(AB/SR, SR/AB, AB/SR), with four bound threads. All terminate normally after
40,002 cycles, with a 25 ns ceiling, the original nodal stability check and no
mass scaling. The exact timed Fortran sources and model metadata are retained.
Response/field figures use trial 1; timing statistics use all three trials.
The exact trial-1 Starter/Engine input cards are retained; repeated trials
use identical input-card hashes for the same mesh/model.

| Mesh | AB Engine median (s) | SR Engine median (s) | SR change (%) | AB element CPU median (s) | SR element CPU median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| coarse | 281.14 | 280.59 | -0.20 | 966.20 | 963.30 |
| fine | 576.52 | 577.21 | +0.12 | 2028.00 | 2035.00 |

Engine and element-force wall times are distinct. CPU user time accumulates
across threads. Native logs, histories, complete trial statistics, response
metrics and sampled signed-J checks are in `examples/golf_ball_impact/results/`.
The three response-history arrays are identical for every mesh/model pair;
all sampled signed Jacobians are positive. The public golf postprocessor was
used to produce these metrics and manuscript figures. The public perforated
postprocessor independently reproduced all archived numerical metrics exactly.

### Neural cost comparison

Nine serial fresh runs compare NN8, NN4x2 and generated two-term SR in three
balanced cyclic rounds. All terminate normally after 200,002 cycles through
the initial 0.020 s with a 100 ns ceiling and no printed added mass. All use
the generated-only shared callback, including the restart-identity check,
a common fresh undeformed Starter restart and a common wave-speed prescription.
The neural gradients retain their original weights. This shared initial-state
identity is a controlled timing convention, not an assertion that the neural
energies equal the symbolic energy.

Independent 60-digit checks at 128 states per model verify the actual native
gradients. Individual errors and source/library hashes are in
`examples/neural_timing/results/preparation_audit.json`. Timings do not
establish full-history neural stability or structural prediction accuracy.

### Scope and reproduction

OpenRadioss-latest-20251211, its GNU Fortran user-library SDK, Linux/WSL and an
Intel Core Ultra 5 235 were used. Scientific expressions, geometry and loads
are frozen; timings remain hardware-dependent. New model files require
regeneration, compilation and matching Starter restarts. The public run
entry points have been exercised with fresh short solver runs. Full discovery
was not repeated in a newly installed Python/Julia environment. Sampled
numerical checks do not prove global material stability or mesh convergence.
