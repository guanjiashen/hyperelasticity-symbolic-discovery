# Final PNAS manuscript artifacts

This directory contains the final revision of the specimen and neural-model
comparison after the kappa update.

## Final silicone model and kappa

The retained two-term isochoric energy is
`0.017142607*(I1^2 - 9) - 1.0762817*(I1^2/I2^4 - 1/9)` MPa, with
`I1 = I1_bar`, `I2 = I2_bar`. Its initial shear modulus is
`G0 = 12*c1 - 4*c2/27 = 0.3651604247` MPa. With the assumed value
`nu = 0.495`, the logarithmic bulk modulus is
`K = 2*G0*(1+nu)/(3*(1-2*nu)) = 36.3943223325` MPa. The same logarithmic
form `U(J) = K*(J - 1 - log(J))` is used for the specimen and the neural
comparison.

The final code-generation source and final generated kernel are in
`source/`.

## Contents

- `specimen/` — final CalculiX specimen run and analysis, including
  `coarse`, `fine`, `half_step`, `slower`, `structural.json`, final
  input decks under `specimen/inputs/`, material and Newton checks, local
  curvature, and the final common-state timing archive.
- `neural_comparison/` — final NN8 and NN4x2 jobs, failure diagnostics,
  accepted-state curvature and effective-tangent mode records.
- `source/` — final `pysr_primary.json`, generated `invariant_models.f90`,
  `material_kernel.f90`, and the generator with final K metadata.
- `figures/` — final manuscript and SI figure PDFs for the specimen and
  neural comparison.
- `nonproportional_strain/` — single-element audit of the OpenRadioss
  `USER01` accumulated strain and stress under nonproportional stretch–shear
  paths, with the optional deformation-gradient variant.
- [Training records](../data/training_records/) — final network weights for
  all six materials, verification instructions and available training history.
- `../examples/lsdyna_mat127_single_element_20261218/` — the R11.2
  `*MAT_127` single-element check.

## Final results

- Specimen: `57.6878` mm at 20 N (`0.68%` above 57.3 mm), path RMSE
  `0.075925`; fine mesh `59.4847` mm and `0.085448`; half-step normalized
  force-history RMSE `0.03299%` and 20 N path RMSE `6.4697e-5`; doubled ramp
  `57.6456` mm and `0.075589`; kinetic/strain ratio `0.02847%` to
  `0.00709%`.
- NN8: `15.8061` N at `t = 0.1134` s, failure in the increment targeting
  `0.1143` s. The last accepted state has no negative sampled-curvature
  points (NN8 minimum `0.1153` MPa; symbolic minimum `0.2355` MPa).
  On these 5,924 states the symbolic law gives total energy densities of
  `3.5625e-5` to `0.7489` MPa. The [standalone scan](specimen/checks/curvature.json)
  and the [NN8 comparison](neural_comparison/diagnostics/accepted.json) use the
  same bulk modulus. Six of seven material passes in the failed increment have negative-curvature
  points. The effective Newton tangent has negative eigenvalues in updates
  2, 3, and 6 of six; update 6 has two. The tracked lowest-mode shares on
  element 5868 nodes are `54.1%`, `43.1%`, and `74.9%`.
- NN4x2: path RMSE `0.065566` (28 experimental positions).
- Timing: NN8/SR median ratio range `1.90`–`2.01`; architecture sweep
  `0.2483`–`55.40` microseconds, about `1.9`–`417` times the symbolic
  reference (`0.13285` microseconds).
- Material check: maximum stress/tangent component differences
  `1.4655e-14` and `5.6843e-14` MPa.
- R11.2 MAT_127 check: the executable follows the logarithmic
  `K*(J - 1 - log(J))` response over the tested J range; the archived
  README records the comparison with the printed manual form.

The final input decks use `K = 36.3943223324938` MPa. The figures were
rendered from the final fields and histories in this release.
