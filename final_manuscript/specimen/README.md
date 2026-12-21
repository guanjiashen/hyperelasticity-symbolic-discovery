# Meunier perforated plate with the primary PySR expression

The finite-element input is the complexity-10 expression selected in
`selection.json`.
The stored coefficients remain at their PySR precision. With
`x = I1_bar` and `y = I2_bar`, the isochoric energy is
`0.017142607*(x**2 - 9) - 1.0762817*(x**2/y**4 - 1/9)` MPa.

The volumetric energy is the logarithmic form
`36.3943223324938*(J - 1 - log(J))` MPa. Its bulk modulus is obtained from
the retained two-term law: `G0 = 12*c1 - 4*c2/27 = 0.3651604247` MPa and,
with `nu = 0.495`, `K = 2*G0*(1+nu)/(3*(1-2*nu)) = 36.3943223325` MPa.
The R11.2 single-element check under
`../../examples/lsdyna_mat127_single_element_20261218` verifies the logarithmic
form.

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

Each case includes a history, summary and individual comparison positions.
The half-step case also retains the path for the 458-point time-step test.
See [the native workflow](../../REPRODUCING.md#recompute-figures-6-and-7-with-calculix)
for the four runs, independent material check and Newton probes.

From the repository root, use the released data without a solver.

```sh
python final_manuscript/specimen/analyze_plate.py --case collect
python final_manuscript/specimen/plot_plate.py
python final_manuscript/neural_comparison/figures.py newton
```

Outputs are under `build/`. For a new run, `analyze_plate.py --work`
writes each processed state to the run's `results/` directory. Pass that
directory to `plot_plate.py --source`.

The figure code independently samples the stretch field at every covered
observation before rendering the panels.
The independent material check is in `checks/material.json`; the two local
Newton tests are in `checks/newton_summary.json`; the NN8 local-curvature
scan is in `checks/curvature.json`. The common-state benchmarks are under
`checks/timing/`, and the neural comparison is in `../neural_comparison/`.
