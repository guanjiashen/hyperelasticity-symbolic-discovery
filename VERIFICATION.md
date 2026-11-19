# Verification record

## Generated constitutive implementation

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

## Complete perforated-specimen reruns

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

## Complete golf-ball reruns and timings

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

## Neural cost comparison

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

## Scope and reproduction

OpenRadioss-latest-20251211, its GNU Fortran user-library SDK, Linux/WSL and an
Intel Core Ultra 5 235 were used. Scientific expressions, geometry and loads
are frozen; timings remain hardware-dependent. New model files require
regeneration, compilation and matching Starter restarts. The public run
entry points have been exercised with fresh short solver runs. Full discovery
was not repeated in a newly installed Python/Julia environment. Sampled
numerical checks do not prove global material stability or mesh convergence.
