# Perforated silicone-rubber specimen

`models/two_term.json` freezes the two-term Laurent energy used in the main
figure. `models/five_term.json` freezes the original five-term comparison law.
Both are deployed exclusively through SymPy-generated gradients; each has a
new matching Starter restart on both meshes.

Inputs preserve the geometry, loading, boundary conditions and output controls:
2,962/7,706 prisms in two thickness layers, 65 mm nominal half-sine ramp over
0.180 s, automatic stable steps, no mass scaling. The same bulk modulus
33.209451430092209 MPa is used. The two-term initial shear modulus is
0.37050559756755735 MPa. History/field intervals are 0.0001/0.0025 s.

From the repository root, run `scripts/run_sympy_fe.py --case
perforated_specimen --model two_term --mesh coarse --work /tmp/perforated`.
Repeat with `five_term` and `fine` to obtain the four complete analyses.

`results/` contains completed solver logs/histories, load-matched fields,
path tables and summary metrics. `postprocessing/` contains geometric field
reconstruction and barycentric sampling utilities. Maximum principal stretch
is the largest singular value of the recovered full 3D deformation gradient.
The selected saved state is nearest to 20 N according to the local 11-point
slope of external work versus grip displacement. Adjacent saved fields are
also interpolated in grip force to assess load-matching sensitivity. Path
comparisons use the same 28 supported experimental points and never bridge
holes. Interpolated fields are estimates, not saved equilibrium states.
