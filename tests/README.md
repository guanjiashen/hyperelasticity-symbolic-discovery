# Generated constitutive-code verification

From the repository root on Linux or WSL, with the declared Python
dependencies and GCC/GFortran installed:

```sh
python -m unittest discover -s tests -p 'test_sympy*.py' -v
```

The tests compile the generated C and Fortran independently, call the
compiled routines through `ctypes`, and compare energy, gradient and Hessian
with 80-digit `mpmath` numerical differentiation of independently written
energy functions. Cases cover polynomials, the two-term Laurent model,
square roots and noninteger powers, exponentials/logarithms, and rational
functions with a sum in the denominator. Both random invariant states and
compatible UT/PS/ET paths are included. Repeated concurrent calls check
that generated scalar routines do not share mutable temporary storage.

Parser tests reject unsupported symbols/operators, executable Python
constructs and invalid reference states. A reproducibility test compares
generated source and model metadata across two output directories.
An output-directory reuse test switches models, languages, adapter and
Hessian options; it checks that old generated files and compiled libraries
are removed, unrelated files are retained, and rejected input preserves
the previous output.
The build test checks that a compiler error is rejected even if an SDK
returns a zero exit status and writes a stub library. Bundle tests check
independent material gradients under concurrent calls and safe regeneration.
Timer-parser tests identify ELEMENT and RESOL by column name, including
the additional contact columns in the golf-ball logs.
Compiler-dependent tests are skipped when GCC or GFortran is unavailable;
passing only the parser tests does not establish compiled-code correctness.

These tests establish implementation consistency in the sampled states.
They do not prove global material stability or structural prediction accuracy.
