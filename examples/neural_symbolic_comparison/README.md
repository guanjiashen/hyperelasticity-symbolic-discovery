# Figure 7. Neural and symbolic constitutive comparison

Figure 7 compares the frozen two-term silicone-rubber law (SR) and the frozen
eight-neuron network (NN8). The two finite-element jobs use the same CalculiX
2.23 native executable, 2,962-element C3D6 mesh, loading, fixed 0.9 ms step,
33.209451430092209 MPa bulk modulus, and consistent tangent implementation.

From the repository root, verify the archived arrays and regenerate the
three panels in a standalone format:

```sh
python examples/neural_symbolic_comparison/reproduce.py --plot figure7.pdf
```

Omit `--plot` for the numerical checks alone. The verification reconstructs
the timing statistics from the raw trial rows, checks the recorded solver
outcomes, and independently differentiates the archived worst constant-volume
rank-one witness using the frozen network weights.

## A. Structural response

- `fe/sr_history.csv` and `fe/nn8_history.csv` contain all accepted states,
  including the undeformed reference. Displacement is in mm. The plotted
  grip force `total_top_constraint_force_N` includes the consistent-mass
  boundary inertia contribution.
- `fe/summary.json`, `fe/iteration_history.csv`, and the solver `.sta` and
  `.cvg` files document the matched settings and completion. SR completed
  200 increments in 400 Newton updates. NN8 accepted 127 increments, reached
  15.9323 N at 0.1143 s, and did not converge at the requested 0.1152 s.
- `fe/nn8_job.inp` shares `mesh.inp` with the
  [Figure 6 coarse case](../calculix_perforated/inputs/coarse).

Use the [CalculiX source and linking instructions](../../src/calculix) to
build the native solver with the SR and NN8 material routines, then run:

```sh
python examples/neural_symbolic_comparison/run_fe.py \
  --solver /path/to/ccx_native --work /tmp/figure7-fe
```

This checks the fresh completion and iteration counts against the archived
cases. The figure script reads the archived, inertia-corrected histories
directly. The load extraction relies on accepted-state data and the mass and
grip-force conventions described in the [Figure 6 example](../calculix_perforated).

## B and C. Compiled material timing

Each call evaluates energy, second Piola–Kirchhoff stress, and the complete
consistent material tangent at a common material state. The compiled
timers exclude global finite-element assembly and solver time.

- `timing/evaluation_trials.csv` is the measured workload batch for panel B.
  Each point summarizes five trials. Bars span their minimum and maximum.
- `timing/architecture_trials.csv` is the separate batch for panel C, with
  depths 1, 2, 4, and 8, widths 8, 16, 32, and 64, and three fixed weight
  realizations per topology. Each cell uses the median across the three
  five-trial seed medians, divided by SR's median from the same batch
  (0.131955 μs per call). The architecture probes are untrained.
- The timing summaries retain workload, measurements, compiler, CPU model,
  and flags. The validation reports retain analytic/finite-difference
  cross-checks at common states.

Generate, compile, and time fresh runs under Linux or WSL with GNU Fortran
and the repository Python dependencies:

```sh
python examples/neural_symbolic_comparison/run_benchmark.py \
  --protocol evaluation --output /tmp/figure7-evaluation
python examples/neural_symbolic_comparison/run_benchmark.py \
  --protocol architecture --output /tmp/figure7-architecture
```

Add `--validate-only` to compile and check numerical outputs without
collecting new timings. The input weights are the frozen `NN8.json` and
`NN4x2.json` in [the earlier benchmark directory](../neural_timing), reused
here as model inputs. The runner deterministically regenerates the controlled
networks from the recorded seeds. Actual timing depends on the system used.

## Local stability diagnosis

`diagnostics/accepted_points.csv` reports the minimum sampled acoustic
curvature for all 5,924 integration points at NN8's last accepted state.
The four negative points belong to adjacent elements 5867 and 5868.
`material_scan.json` includes the deformation gradient and directions for
independent direct-energy verification. `accepted_witness.json` relates
the worst constant-volume witness to the measured calibration paths.
`tracked_mode.json`, `projected_mode.json`, and `tangent_spectra.json` retain
the effective Newton tangent diagnostics from the archived run, including
the negative mode in updates 1, 2, and 4 of the failed increment.
`trial_passes.csv` summarizes the separate material-call replay.

The directional scans describe the sampled states and directions of these
particular fitted laws. `provenance.json` identifies the original archived
inputs and SHA-256 checksums, including when the release retains selected
columns or records from those inputs.
