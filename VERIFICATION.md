# Verification record

## SymPy generator validation (2026-11-18)

The new expression-to-code path has independent validation in addition to
the historical snapshot checks below. Six unittest cases passed, including
actual C/Fortran compilation and concurrent calls, parser rejection, package
input, reproducible generation and output-directory reuse. Five model classes at 140 states per
class were compared with independently written energies and 80-digit
`mpmath` numerical differentiation. The largest error over energy, gradient
and Hessian, scaled by `max(1, abs(reference))`, was
`4.4390957206082455e-16` for both languages.

Fresh OpenRadioss Starter/Engine smoke runs of the new two-term Laurent law
and a separate exponential/logarithmic law terminated normally at 0.2 ms
with a 100 ns step (2,001 cycles; 2,962 elements; two threads). Wrong-model
metadata and cross-model restart controls both failed with exit status 1.
These are implementation checks, not a new full structural-prediction
validation or proof of material stability. Summary values and environment
versions are in `examples/sympy_codegen/validation_summary.json`.

Nine new fixed-step Engine runs compare the generated two-term gradient
with the two retained neural evaluators in the same callback. All runs
terminate normally after 200,002 cycles at 100 ns through 0.0200 s; no
printed added mass is present. At the 200 positive-cycle printed states,
the generated SR implementation reproduces the previous implementation
of the same energy exactly. The current generator also reproduces the
timed Fortran kernel byte-for-byte after the output-lifecycle fix.
Individual runs, controls and timer definitions are recorded in
`examples/sympy_codegen/timing_summary.json`.

The following notes describe the archived release and its remaining limits.

## Initial publication checks (2026-10-08)

Performed against the curated source layout using the existing WSL Python
environment (not a newly installed clean environment):

- All 59 Python source files parsed successfully.
- Neural-training `main.py --help` imported and completed successfully.
- Exporting the frozen Meunier material package produced the expected
  six-term polynomial (five nonconstant terms), reference shear modulus
  0.3332051983 MPa and bulk modulus 33.20945143 MPa.
- The relocated single-thread material-point audit completed successfully,
  including million-point derivative comparisons and 20,000 pointwise calls.

The underlying coarse and refined Meunier ball-impact analyses terminated
normally before preparation of this publication. Their frozen history and
QA tables are included; the entire simulation was not rerun from a clean
checkout for this upload.

Dependency pinning, clean-environment full discovery, historical plotting
path adaptation and complete solver workflows remain to be validated.
No DOI or validated version release is claimed by this source/data upload.

## Directory consolidation (2026-10-08)

The top-level source/data layout was consolidated into `src`, `data`,
`examples`, `scripts`, and `LICENSES`. OpenRadioss integration is under
`src/openradioss`; the material-point audit is under `examples/material_point`.
Frozen figure tables are under `data/figure_data`. The duplicate Meunier
model files were verified byte-for-byte against the canonical files in
`examples/figure10_cann_csr/nn_cache/output` before removal.
Repository references and figure-data input paths were updated. Full
clean-environment discovery and solver validation remain outstanding.

Validation of the consolidated layout used the existing WSL environment:

- All 59 Python sources parsed successfully.
- Training and exporter help entry points completed.
- Exporting the canonical material package reproduced material.flat byte-for-byte.
- Figure 2, Figure 3 and SI convergence plotting scripts read the relocated
  tables and rendered successfully to a temporary output directory.
