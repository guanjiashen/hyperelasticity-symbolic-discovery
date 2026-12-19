# Meunier perforated plate with the primary PySR expression

The finite-element input is the complexity-10 expression selected in
`../pysr_rational_silicone_20261215/original_seed_42/selection.json`.
The stored coefficients remain at their PySR precision. With
`x = I1_bar` and `y = I2_bar`, the isochoric energy is
`0.017142607*(x**2 - 9) - 1.0762817*(x**2/y**4 - 1/9)` MPa.

The volumetric energy is the logarithmic form
`36.3943223324938*(J - 1 - log(J))` MPa. Its bulk modulus is obtained from
the retained two-term law: `G0 = 12*c1 - 4*c2/27 = 0.3651604247` MPa and,
with `nu = 0.495`, `K = 2*G0*(1+nu)/(3*(1-2*nu)) = 36.3943223325` MPa.
The R11.2 single-element check under
`simulation/lsdyna_mat127_single_element_20261218` verifies the logarithmic
form. The previously generated quadratic-volumetric results are kept in
`../meunier_pysr_primary_quadratic_20261215/` and were not used for the final manuscript.

The two meshes retain their archived displacement loading, native two-point
C3D6 quadrature, consistent mass, fixed step size and prescribed density.
The coarse and fine runs each completed 200 increments to 0.18 s. The two
coarse-mesh controls use 400 increments to 0.18 s and 200 increments to
0.36 s, respectively.

| Case | Grip displacement at 20 N (mm) | Path stretch RMSE, projected | Path stretch RMSE, direct |
| --- | ---: | ---: | ---: |
| Coarse | 57.6878 | 0.07592 | 0.08846 |
| Fine | 59.4847 | 0.08545 | 0.09952 |
| Coarse, half time step | 57.6964 | 0.07589 | 0.08845 |
| Coarse, doubled ramp duration | 57.6456 | 0.07559 | 0.08819 |

Each RMSE uses the same 28 covered experimental path positions at the first
increasing 20 N crossing. The measured grip displacement is 57.3 mm.
`structural.json` records the force brackets, energies, recovery metrics,
temporal controls and hashes. `coarse/` and `fine/` retain the nodal states
and experimental samples used for the figures.

Run from the manuscript root with Linux, Python, NumPy, SymPy and a built
CalculiX 2.23 core. Set `CCX_CORE` to its built `src` directory and `WORK`
to a fresh output directory. The archived run used
`~/codex_runs/meunier_pysr_primary_kappa363943_20261219` in WSL.

```sh
python3 -B simulation/meunier_pysr_primary/plate.py --core "$CCX_CORE" --work "$WORK"
for variant in coarse fine half_step slower collect; do
  OPENBLAS_NUM_THREADS=1 python3 -B simulation/meunier_pysr_primary/analyze_plate.py --work "$WORK" --case "$variant"
done
python3 -B simulation/meunier_pysr_primary/plot_plate.py
```

The figure command requires Matplotlib and LaTeX. It independently samples
the stretch field at every covered observation before rendering the panels.
The independent material check is in `checks/material.json`; the two local
Newton tests are in `checks/newton_summary.json`; the NN8 local-curvature
scan is in `checks/curvature.json`. The common-state benchmarks are under
`checks/timing/`, and the neural comparison is in
`r3_checks/miehe_neural_main/`.
