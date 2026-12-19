# R11.2 `*MAT_127` single-element check

This directory records a six-element check of the LS-DYNA R11.2 Arruda--Boyce
keyword `*MAT_127` used in the manuscript. Its purpose is twofold:

1. determine the small-shear response associated with the keyword `G` field;
2. determine the hydrostatic response of the R11.2.0 executable and compare
   it with the quadratic expression printed in the R11 manual.

## Solver and deck

The run used the LS-DYNA SMP double-precision executable `lsdyna_dp.e`,
version R11.2.0, revision `R11.2-66-g4cdf4c9c50` (1 SMP thread). The version banner is in `solver.log`; site-specific license and host information has been removed from this public copy. The executable was launched through
`/usr/bin/script -q -e -f -c ... /dev/null`; launching this installation
without a pseudo-terminal produced a buffer-overflow abort.

The deck `mat127_single_element.k` contains six independent 1 mm^3
complete-integration elements, one per material. The cover cards use
K = 483.333333 MPa and G = 48.7831405 MPa; the core cards use
K = 1436.11561 MPa and G = 14.0585077 MPa. All cards use N = 25 and
density 1.13388e-9 tonne/mm^3. Three deformation modes are prescribed:

- simple shear F = I + gamma * e1 outer e2 with gamma = 1e-3;
- hydrostatic compression F = 0.9 I, J = 0.729;
- hydrostatic expansion F = 1.1 I, J = 1.331.

The ramp reaches its prescribed deformation at 0.0005 s and then holds to
0.005 s. Final element stresses are read from `elout` and stored internal
energies from `matsum`; `analyze.py` regenerates `analysis.json`.

## Results

For the shear elements the final Cauchy shear stresses were 0.050000 MPa
(cover) and 0.014409 MPa (core). These are the small-shear moduli
G0 = 50.000 and 14.409 MPa, or 1.024944 G for N = 25; the five-term
Arruda--Boyce series evaluated at I1 = 3 gives the same factor. The keyword
`G` is therefore the series prefactor, not the exact small-shear modulus.
The stored shear energies agree with 0.5 G0 gamma^2 per reference volume.

For the hydrostatic elements, the final Cauchy normal stresses and stored
energies are:

| Material | J | observed stress (MPa) | K(1-1/J) | K(J-1) | observed energy (N mm) | K(J-1-ln J) | K(J-1)^2/2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cover | 0.729 | -179.71 | -179.675 | -130.983 | 21.799 | 21.789 | 17.748 |
| cover | 1.331 | 120.18 | 120.198 | 159.983 | 21.784 | 21.784 | 26.477 |
| core | 0.729 | -533.96 | -533.865 | -389.187 | 64.758 | 64.742 | 52.735 |
| core | 1.331 | 357.10 | 357.141 | 475.354 | 64.725 | 64.725 | 78.671 |

The observed stresses and energies follow the logarithmic form
U(J) = K(J - 1 - ln J), with U'(J) = K(1 - 1/J), to the precision of the
printed `elout`/`matsum` values (stress differences below 0.02% and energy
differences below 0.05%). The quadratic manual form would differ by 18-37%
in energy and stress over these two J values. The R11.2.0 executable used
here therefore does **not** follow the quadratic form printed in the R11
manual. The final manuscript uses the measured logarithmic response in both
the LS-DYNA reference comparison and the generated OpenRadioss and CalculiX
materials.

## Files

- `mat127_single_element.k` -- input deck.
- `deck_manifest.json` -- material/load definitions in machine-readable form.
- `elout`, `matsum`, `glstat`, `messag` -- solver output.
- `solver.log` -- version and normal-termination record (site-specific license
  and host information removed).
- `run_mat127_single.sh` -- generic launch record; set site-specific licensing
  variables in the shell.
- `analyze.py`, `analysis.json` -- final-state extraction and comparison.
