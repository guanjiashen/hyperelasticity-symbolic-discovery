# From neural material learning to executable constitutive laws

This repository accompanies the manuscript of the same title. It contains
code, processed stress data, and finite-element examples for learning compact
hyperelastic strain-energy laws and deploying them in native material
routines. An invariant-based neural energy supplies symbolic-regression
targets. Candidate deletions are tested by refitting to the measured stresses
within a fixed error budget based on the initial symbolic expression.

## Final PNAS revision

The final revision uses the logarithmic volumetric energy and the retained
two-term silicone law with `G0 = 0.365160 MPa` and `K = 36.3943 MPa`
(assumed `nu = 0.495`). Final specimen and neural-comparison data, final
code-generation sources, and the R11.2 `*MAT_127` single-element check are
available under [final_manuscript](final_manuscript) and
[examples/lsdyna_mat127_single_element_20261218](examples/lsdyna_mat127_single_element_20261218).
The `examples/discovery` and `examples/golf_ball_cross_solver` directories
support the final manuscript; `examples/calculix_perforated` and
`examples/neural_symbolic_comparison` retain the preceding R3 results and
configurations.

## Manuscript figures

| Figures | Reproduction files |
| --- | --- |
| 2–4 · Constitutive discovery | [Six material cases, Mooney–Rivlin recovery under stress noise, and polymer-gel pruning](examples/discovery). Includes the seed-42 PySR selection, the search-sensitivity archive, and the six-case full-basis control. |
| 5, S2–S3 · Golf-ball impact | [Logarithmic-volume OpenRadioss runs and archived LS-DYNA Arruda–Boyce reference](examples/golf_ball_cross_solver). The primary `results/` are the Miehe reference comparison; the quadratic alternative remains under `results/quadratic`. |
| 6, S4 · Perforated specimen | [Final two-term CalculiX run with K = 36.3943 MPa](final_manuscript/specimen). Includes final inputs, mesh and step-size checks, the 20 N stretch profiles, local Newton diagnostics, and timing. |
| 7, S5 · Neural and symbolic models | [Final matched CalculiX jobs, material-point timings, and failure-increment localization](final_manuscript/neural_comparison). Includes frozen records for the symbolic law, NN8, and NN4x2. |

The example guides give separate commands for frozen-data replay and fresh
solver execution. The [verification record](VERIFICATION.md) lists the tests,
their outcomes, and the scope of the figures.

The preceding [CalculiX specimen example](examples/calculix_perforated) and
[neural comparison example](examples/neural_symbolic_comparison) retain the
R3 results and configurations.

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
- [CalculiX implementation](src/calculix) contains the material interfaces
  and the R3 code-generation configuration. The final generated kernel and
  final configuration are in [final_manuscript/source](final_manuscript/source).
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
