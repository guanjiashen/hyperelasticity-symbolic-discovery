# From neural material learning to executable constitutive laws

This repository accompanies the manuscript of the same title. It contains
code, processed stress data, and finite-element examples for learning compact
hyperelastic strain-energy laws and deploying them in native material
routines. An invariant-based neural energy supplies symbolic-regression
targets. Candidate deletions are tested by refitting to the measured stresses
within a fixed error budget based on the initial symbolic expression.

## Manuscript figures

| Figures | Reproduction files |
| --- | --- |
| 2–4 · Constitutive discovery | [Six material cases, Mooney–Rivlin recovery under stress noise, and polymer-gel pruning](examples/discovery). Includes the seed-42 PySR selection, the search-sensitivity archive, and the six-case full-basis control. |
| 5, S2–S3 · Golf-ball impact | [Quadratic-volume OpenRadioss runs and archived LS-DYNA Arruda–Boyce reference](examples/golf_ball_cross_solver). Includes both meshes, response histories, field snapshots, verified input preparation, and the native execution command. |
| 6, S4 · Perforated specimen | [Quadratic-volume CalculiX run with the primary PySR silicone law](examples/calculix_perforated). Includes mesh and step-size checks, the 20 N stretch profiles, and local Newton diagnostics. |
| 7, S5 · Neural and symbolic models | [Matched CalculiX jobs, material-point timings, and failure-increment localization](examples/neural_symbolic_comparison). Includes frozen records for the symbolic law, NN8, and NN4x2. |

The example guides give separate commands for frozen-data replay and fresh
solver execution. The [verification record](VERIFICATION.md) lists the tests,
their outcomes, and the scope of the figures.

## Installation and material implementations

For the Python discovery and plotting tools, install the dependencies in
a virtual environment.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_sympy*.py' -v
~~~

- [Neural energy and symbolic discovery](src/nn_invariant) contains the
  training, search and coefficient refitting code.
- [OpenRadioss implementation](src/openradioss) generates native Fortran
  invariant gradients and supports multi-material USER01 libraries.
- [CalculiX implementation](src/calculix) generates the two-term energy
  kernel and contains the material interfaces for stress and the consistent
  tangent. The example guide gives the build and execution steps.
- LS-DYNA comparison decks require a separately licensed LS-DYNA executable.

## Data and earlier examples

[Experimental data](data/README.md) describes the digitized inputs,
units and attribution. [Component licenses](LICENSES/README.md) documents
the scope of the upstream licenses. [MANIFEST.json](MANIFEST.json) lists
file sizes and SHA-256 checksums.

The [immutable earlier companion snapshot](https://github.com/guanjiashen/hyperelasticity-symbolic-discovery/tree/dd5de64f1f155ec46583bf78da17bc4641b9aa99)
preserves the preceding manuscript code and artifacts. The
[older OpenRadioss golf comparison](examples/golf_ball_impact),
[explicit perforated specimen](examples/perforated_specimen), and
[explicit neural timing](examples/neural_timing) remain available to
document those solver tests and their input configurations.
