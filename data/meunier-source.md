# Meunier data used in the main-text identification panel

The files in `experimental/Meunier_2008/` contain the experimental markers
used in the main-text silicone-rubber identification panel.

These are the tensile subsets of the silicone-rubber data of Meunier et al.
(2008), as reproduced in Figure 9 of Zhan et al. (2023).
The published files retain the calibration inputs' numerical values.

| Mode | Measured points |
| --- | --- |
| Uniaxial tension (UT) | 16 |
| Pure shear (PS) | 16 |
| Equibiaxial tension (ET) | 12 |
| Total | 44 |

Each row contains nominal stress in MPa followed by dimensionless stretch.
The files contain measured points only. The NN_invariant loader prepends
`(stress, stretch) = (0, 1)` to each mode, producing 47 samples in total.
The reference anchors are not additional experimental measurements.

The frozen discovery checkpoints are in `data/discovery/meunier`.
Current generated-code FE energies and results are in
`examples/perforated_specimen`. These calibration inputs are unchanged.

Original experimental attribution and source-data terms remain applicable;
this update does not assign a new dataset license.
