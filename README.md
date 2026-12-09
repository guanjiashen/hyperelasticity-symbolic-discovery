# Hyperelasticity Symbolic Discovery

Code, processed data and finite-element examples for discovering compact
hyperelastic strain-energy functions from stress measurements. An
invariant-based neural energy provides targets for symbolic regression.
Candidate terms are tested by refitting to the measured stresses under a
fixed error budget. The selected equations supply the stress and, in
implicit analysis, the consistent material tangent.

## Manuscript figures

| Figures | Data and commands |
| --- | --- |
| 2?4 ? Constitutive discovery | [Six case studies, Mooney?Rivlin recovery and noise study, and polymer-gel simplification](examples/discovery). |
| 5 ? Explicit golf-ball impact | [OpenRadioss two-term law and LS-DYNA Arruda?Boyce reference](examples/golf_ball_cross_solver), with both meshes, response histories, field snapshots and wall times. |
| 6 ? Implicit perforated specimen | [CalculiX model and experimental comparison](examples/calculix_perforated), with the C3D6 mesh inputs, 20 N validation, and Newton checks. |
| 7 ? Neural and symbolic comparison | [Matched CalculiX loading histories, material evaluation timings and convergence diagnosis](examples/neural_symbolic_comparison). |

The example guides give the commands for frozen-data checks and distinguish
these from solver reruns. The frozen configurations preserve the equations
and coefficients used in the figures. A fresh stochastic discovery run
can produce another candidate. See [the verification record](VERIFICATION.md)
for the checks carried out and their scope.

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

The [older OpenRadioss golf comparison](examples/golf_ball_impact),
[explicit perforated specimen](examples/perforated_specimen), and
[explicit neural timing](examples/neural_timing) remain available to
document those solver tests and their input configurations.
