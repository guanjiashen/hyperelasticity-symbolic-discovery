# Data provenance

`experimental/` preserves numerical nominal-stress/deformation inputs from
the discovery workspace. Column order in `stress_stretch.txt` is nominal
stress followed by stretch (or shear amount), not the reverse. Confirm the
mode-specific conventions before use. Stress-free reference anchors can be
inserted by the loader and should not be counted as measured points.

- `Treloar_1944`: digitized vulcanized-rubber curves, Treloar (1944), MPa.
- `Meunier_2008`: the silicone-rubber tensile data used for the main-text
  identification panel (Figure 2A), from Meunier et al. (2008)
  as reproduced by Zhan et al. (2023), MPa. The files contain 16 UT, 16 PS,
  and 12 ET measurements; three zero-stress reference anchors are added by
  the loader, giving 47 samples. See `meunier-source.md`. The secondary
  digitized Figure 11 comparison is
  `Meunier_2008/zhan_fig11_experiment.csv`.
- `Yohsuke_2011`: digitized polymer-gel curves, Bitoh et al. (2011), kPa.
- `Budday_2017_brain_CX`: cortex tension/compression and shear, Budday et al.
  (2017), as distributed with Linka et al. (2023) in LivingMatterLab/CANN, kPa.
  See `brain-source.md` for source workbook and extraction conventions.

Original publication figures, scans and workbooks are not redistributed here.
The original experiments remain attributable to their authors; inclusion of
processed numeric tables does not assert ownership of the underlying data
or assign a new data license. Preserve these citations and source terms.
The local CANN source license is retained in `../LICENSES/CANN-MIT.txt`;
it is not asserted as a blanket license for every experimental dataset.

[Figure 2–4 source data](figure_data/current) contain the final manuscript's
frozen stress samples, neural predictions, symbolic candidates, pruning
diagnostics, and timing records. See the
[figure reproduction guide](../examples/discovery) for plots and refits.
Synthetic generators are in `../src/nn_invariant/preprocess/synthetic_data.py`.

[Final training records](training_records) archive the recovered final-used
neural checkpoints and loss/seed records.  The final-used rubber, gel and
brain checkpoints and their original split/initialization/stopping records
were not preserved; the remaining final frozen predictions and architecture
records are identified there.
