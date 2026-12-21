# Silicone neural comparison with the R11.2 logarithmic bulk law

This directory repeats the fitted-network comparison with the R11.2-verified
volumetric energy `U(J) = K (J - 1 - log J)`, `K = 36.3943223324938` MPa.
The comparison uses the companion specimen histories and timings. This
directory provides the neural drivers, matrix capture, acoustic scans and
plotting routines.

## Structural results

NN8 accepts 126 increments and reaches 15.8060923 N at t = 0.1134 s.
Increment 127 (target 0.1143 s) fails to converge. NN4x2 completes 200
increments and gives a recovered path RMSE of 0.0655663 against the 28
experimental positions.

The last accepted NN8 state has no negative sampled-curvature points
(minimum 0.1153 MPa), while the symbolic model has minimum 0.2355 MPa
there. The failed increment contains seven material passes; they have
negative-curvature counts 4, 4, 4, 0, 4, 4 and 4. The effective Newton
tangent has negative eigenvalues in updates 2, 3 and 6 of the six attempted
updates; update 6 has two. The tracked lowest-mode shares on the nodes of
element 5868 are 54.1%, 43.1% and 74.9%.

## Timing

The same common-state protocol gives NN8/SR median ratios of 1.90-2.01.
The architecture sweep gives a symbolic reference of 0.1329 microseconds and
network evaluation times from 0.2483 to 55.40 microseconds (about 1.9-417
times the symbolic cost). The table is in
`../specimen/checks/timing/figure_metrics.json`.

## Reproduction

The decks are under `decks/`, the solver records under `fe/`, and the
failure diagnostics under `diagnostics/`. Run from the repository root.

```sh
python final_manuscript/check_results.py
python final_manuscript/neural_comparison/figures.py
```

The plotter uses the released records. It accepts `comparison`, `newton`,
or `localization` to render one group, and `--output` to select a folder.
The [native workflow](../../REPRODUCING.md#recompute-figures-6-and-7-with-calculix)
rebuilds the solver, replays the failed increment and checks the new results.
All fresh files are kept in separate work directories.
