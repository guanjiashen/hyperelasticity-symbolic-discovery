# Figures 7 and S5. Neural and symbolic constitutive comparison

> This directory documents the preceding R3 package. The final
> neural-comparison run, with `K = 36.3943` MPa and logarithmic volumetric
> energy, is in
> [final_manuscript/neural_comparison](../../final_manuscript/neural_comparison);
> the final specimen is in
> [final_manuscript/specimen](../../final_manuscript/specimen).

The current runs use the two-term PySR silicone law and the quadratic volumetric
energy $K(J-1)^2/2$, with $K=33.209451430092209$ MPa. The two frozen neural
models use that same volumetric term. The CalculiX 2.23 jobs share the
2,962-element C3D6 mesh, loading, fixed 0.9 ms step and consistent tangent
formulation. The neural weights are the frozen `NN8.json` and `NN4x2.json`
in [the neural model archive](../neural_timing).

From the repository root, verify the data and reproduce the panels with Python,
NumPy, mpmath and Matplotlib:

```sh
python examples/neural_symbolic_comparison/reproduce.py \
  --plot figure7.pdf --plot-si figureS5.pdf
```

Omit both plot options for the numerical checks alone. The script verifies the
file checksums, solver outcomes, 20 N stretch errors, timing statistics and
directional curvature by independent differentiation of the archived energy
witnesses. [Provenance](provenance.json) lists the source records and hashes.

## Structural response and native replay

The accepted-state histories contain the undeformed reference. They report grip
displacement in mm and `total_top_constraint_force_N`, which includes the
consistent-mass boundary inertia contribution. SR and NN4x2 complete all 200
increments in 400 Newton updates. NN8 accepts 126 increments, reaches
15.77518 N at 0.1134 s and stops during increment 127, which targets 0.1143 s.
The 28-position path stretch RMSE at 20 N is 0.07644 for SR and 0.06562 for
NN4x2 with area projection. Figure 7 plots SR and NN8.

`fe/summary.json`, the histories, and the archived `.sta` and `.cvg` logs
record the outcomes for all three runs. `fe/*_predictions_20n.csv` stores the
simulated stretches at the covered positions. The [specimen example](../calculix_perforated)
defines the reconstruction and data provenance.

Use the [CalculiX source and linking instructions](../../src/calculix) to build
the executable with the `generate_material.py --energy pysr` sources. Then run:

```sh
python examples/neural_symbolic_comparison/run_fe.py \
  --solver /path/to/ccx_native_pysr --work /tmp/figure7-fe
```

The runner checks the completion, failed increment and Newton update counts.
It reads the same coarse mesh and load deck as Figure 6 and substitutes only
the neural model selector and heading for the two neural jobs.

## Complete material-kernel timing

Each timed call evaluates energy, second Piola–Kirchhoff stress and the
consistent material tangent at one of 4,096 common states with positive $J$.
The CPU times are measured in the compiled material-point loop, excluding
compilation, setup, I/O and finite-element assembly and solution. Figure 7B
uses medians of five trials and bars spanning their minima and maxima. The
NN8/SR ratio over the six measured workloads is 1.827–2.509.

Figure 7C uses three untrained weight realizations per topology. Each cell
takes the median of the three five-trial seed medians and divides it by the SR
median measured in that batch (0.132764 μs per call). The raw trial files and
their summary and validation reports record workload, compiler, CPU and flags.

Generate and validate the current kernels, then optionally collect fresh
timings under Linux or WSL with GNU Fortran:

```sh
python examples/neural_symbolic_comparison/run_benchmark.py \
  --protocol evaluation --energy pysr --output /tmp/figure7-evaluation
python examples/neural_symbolic_comparison/run_benchmark.py \
  --protocol architecture --energy pysr --output /tmp/figure7-architecture
```

`--validate-only` compiles and checks the kernels without timing. `--cpu` pins
the timed workload to a given logical CPU in the process affinity mask.
The earlier Laurent/logarithmic-volume benchmark is available via the
historical `--energy laurent` configuration.

## Figure S5. Failure-increment localization

`diagnostics/accepted_points.csv` contains NN8's 5,924 last-accepted-state
integration points. Their sampled minima are positive. The companion
`sr_accepted.json` records the current PySR law evaluated at those same
states. The six trial-state evaluations of the failed increment contain
2, 4, 4, 4, 4 and 4 affected integration points. The four points plotted in
Figure S5A come from evaluation five and belong to elements 5867 and 5868.
Its minimum curvatures are −0.34415 MPa without the volume constraint and
−0.33486 MPa with it. Each trial JSON contains the deformation gradient and
rank-one directions used to check the recorded minima.

The effective Newton matrix has a negative mode on updates three and five.
The six nodes of element 5868 contain 42.5% and 49.3% of the respective
squared mode norms (Figure S5B). The curvature scans and effective-tangent
spectra describe the sampled states of this comparison.
