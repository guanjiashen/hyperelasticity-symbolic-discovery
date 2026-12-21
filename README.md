# From neural material learning to executable constitutive laws

This repository accompanies the manuscript of the same title. It contains
the final code, processed stress data, and finite-element examples for
learning compact hyperelastic strain-energy laws and deploying them in native
material routines.

## Final revision

The final manuscript uses the logarithmic volumetric energy and the retained
two-term silicone law with `G0 = 0.365160 MPa` and `K = 36.3943 MPa`
(assumed `nu = 0.495`).

- [final_manuscript](final_manuscript) contains the final specimen and
  neural-comparison inputs, results, checks, timing, figures, and
  code-generation source.
- [examples/discovery](examples/discovery) contains the Figure 2–4 discovery
  data and plotting/refitting guide.
- [examples/golf_ball_cross_solver](examples/golf_ball_cross_solver) contains
  the final Figure 5 logarithmic-volume golf-ball comparison and the archived
  LS-DYNA Arruda–Boyce reference.
- [examples/lsdyna_mat127_single_element_20261218](examples/lsdyna_mat127_single_element_20261218)
  contains the R11.2 `*MAT_127` single-element check.
- [data](data/README.md) contains the experimental tables and the final
  Figure 2–4 source data. [Training records](data/training_records) link to
  the final neural weights for all six cases and explain how to verify the
  rubber, gel and brain models against the Figure 2 targets.
- [src](src) contains the discovery, OpenRadioss, and CalculiX
  implementations. [src/calculix](src/calculix) and
  [final_manuscript/source](final_manuscript/source) carry the final
  two-term configuration and generated kernel.

`examples/calculix_perforated` and the input/model JSONs under
`src/neural_models` are the support files used by the final specimen and
neural scripts.

## Installation and tests

For the Python discovery and plotting tools, install the dependencies in a
virtual environment.

```sh
python -m pip install -r requirements.txt
python examples/discovery/verify_nn_weights.py
python -m unittest discover -s tests -p 'test_sympy*.py' -v
```

The compiled material checks require the GCC/GFortran toolchain used by the
corresponding examples. The LS-DYNA comparison decks require a separately
licensed LS-DYNA executable.

## Data and licensing

[Data provenance](data/README.md) describes the experimental inputs, units,
source attribution, and the final Figure 2–4 data. [Component licenses](LICENSES/README.md)
documents the scope of the upstream licenses. [MANIFEST.json](MANIFEST.json)
lists file sizes and SHA-256 checksums. The [verification record](VERIFICATION.md)
lists the final tests and their scope.
