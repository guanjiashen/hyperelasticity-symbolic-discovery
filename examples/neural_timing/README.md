# Neural versus generated symbolic constitutive cost

Frozen NN8 (2–8–1, 33 parameters) and NN4x2 (2–4–4–1, 37 parameters) weights
are retained in JSON. Both use the same arbitrary-depth Softplus Fortran
gradient evaluator. The symbolic model is the fixed two-term Laurent energy
from `../perforated_specimen/models/two_term.json`.

All nine fresh runs share the generated-only USER01 callback, including its
model-identity guard, and a new undeformed generated-model Starter restart.
The common bulk modulus is 33.209451430092209 MPa and the wave-speed shear
parameter is 0.37050559756755735 MPa. This common wave-speed prescription
isolates evaluation cost; neural stresses retain their own learned gradients.

The coarse mesh is run through the initial 0.020 s with a 100 ns ceiling,
original nodal stability check and no mass scaling. Three cyclic rounds
balance execution order. One domain, eight bound threads, double precision
and the SDK's -O3 options are used. ELEMENT includes constitutive work,
kinematics and internal-force integration. Engine wall is CURRENT ENGINE
elapsed; Engine CPU is the RESOL user subtotal. Preprocessing, code generation,
compilation and Starter are excluded. These timings do not establish
full-history neural stability or structural accuracy.

`results/` contains individual logs, timer summaries, generated source hashes
and independent compiled-gradient checks against high-precision energies.

From the repository root, with `OPENRADIOSS_ROOT` set:

```sh
python examples/neural_timing/run.py --work /tmp/neural-cost
```

`--prepare-only` generates and compiles all three libraries, checks their
native gradients, and creates a new Starter restart without running the
nine timed Engine trials. Use an empty work directory for each invocation.
