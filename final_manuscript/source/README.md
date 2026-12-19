# Final code-generation source

The final two-term isochoric energy is
`0.017142607*(I1^2 - 9) - 1.0762817*(I1^2/I2^4 - 1/9)` MPa. The initial
shear modulus is `G0 = 0.3651604247` MPa; the assumed value `nu = 0.495`
gives `K = 36.3943223325` MPa.

`invariant_models.f90` is the final generated kernel used by the specimen
and neural jobs. `pysr_primary.json` records the retained coefficients and
final bulk modulus. `generate_material.py` is the final metadata copy;
`material_kernel.f90` supplies the logarithmic volumetric material and
UMAT interface.

The repository-root `src/calculix` directory documents the preceding R3
configuration. The final generated kernel and config in this directory
supersede it for the final manuscript.
