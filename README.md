# From neural material learning to executable constitutive laws

This repository accompanies the manuscript of the same title. It contains
the final code, processed stress data, and finite-element examples for
learning compact hyperelastic strain-energy laws and deploying them in native
material routines.

## Reproduce the published results

Start in the repository root with Python 3.12. Install the [system
dependencies](REPRODUCING.md#environment) for your workflow. In a fresh Linux
or WSL environment run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --all
```

| Command | What it does |
| --- | --- |
| `python reproduce.py --verify` | Checks file hashes, replays neural predictions and symbolic fits, and verifies impact, specimen, diagnostic, timing and code-generation results. |
| `python reproduce.py --figures` | Rebuilds 14 PDF panels for Figures 2–7 and the SI from the archived data. |
| `python reproduce.py --all` | Runs both workflows. |

Outputs go to `build/reproduction/`, including `report.json`, numerical
results and a `figures/` folder. Add `--publication-fonts` with the
[optional packages](REPRODUCING.md#publication-labels) to match the two
final SI impact panels. A Windows figure-only profile is provided.

## Repeat the calculations

The [reproduction guide](REPRODUCING.md) gives commands for each stage.
[Verification results](VERIFICATION.md) include numerical comparisons
with the manuscript.

| Stage | Independent runs | Records |
| --- | --- | --- |
| [Neural training and sampling](REPRODUCING.md#training-and-symbolic-search) | Six fits, 12 Arruda–Boyce starts and 480 sampled states | [Training histories](data/reproduction/training) and [seed selection](data/reproduction/ab_starts) |
| [Symbolic regression](REPRODUCING.md#pysr-searches) | Six primary searches, nine additional silicone runs and 265 Mooney–Rivlin runs | [Selections and candidate tables](data/reproduction/searches.json.gz) |
| [Ball impact and element tests](REPRODUCING.md#impact-and-single-element-solvers) | OpenRadioss and LS-DYNA on both meshes, plus the six LS-DYNA MAT_127 elements | [Histories and comparisons](data/reproduction/impact) |
| [CalculiX](REPRODUCING.md#recompute-figures-6-and-7-with-calculix) | Plate, neural and local Newton calculations | [Specimen and diagnostic results](final_manuscript) |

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
  the final Figure 5 logarithmic-volume golf-ball comparison and the
  LS-DYNA Arruda–Boyce reference.
- [examples/lsdyna_mat127_single_element_20261218](examples/lsdyna_mat127_single_element_20261218)
  contains the R11.2 `*MAT_127` single-element check.
- [data](data/README.md) contains the experimental tables and the final
  Figure 2–4 source data. [Training records](data/training_records) link
  the six sets of final neural weights to their Figure 2 targets.
- [src](src) contains the discovery, OpenRadioss, and CalculiX
  implementations. [src/calculix](src/calculix) and
  [final_manuscript/source](final_manuscript/source) carry the final
  two-term configuration and generated kernel.

`examples/calculix_perforated` and the input/model JSONs under
`src/neural_models` are the support files used by the final specimen and
neural scripts.

## Data and licensing

[Data provenance](data/README.md) describes the experimental inputs, units,
source attribution, and the final Figure 2–4 data. [Component licenses](LICENSES/README.md)
documents the scope of the upstream licenses. [MANIFEST.json](MANIFEST.json)
lists file sizes and SHA-256 checksums. The [verification record](VERIFICATION.md)
lists the final tests and their scope.
