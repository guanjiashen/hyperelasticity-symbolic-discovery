# Nonproportional single-element strain check

This directory records the single-element audit of the OpenRadioss
\texttt{USER01} strain input used in the final impact comparison.

The final impact decks use a linear TETRA4 formulation with
\texttt{Ismstr=4}. At this setting OpenRadioss supplies the solver's accumulated
total strain through \texttt{EPS}; it does not supply the deformation gradient
at \texttt{USER01}. The generated material routine interprets the supplied
tensor as the left logarithmic strain. We tested that interpretation on two
nonproportional homogeneous paths of a single TETRA4 element using the final
core material law:

- \texttt{moderate}: $\lambda=1+0.1\,t/T$, $\gamma=0.2(t/T)^2$;
- \texttt{strong}: $\lambda=1+0.3\,t/T$, $\gamma=0.5(t/T)^2$.

For each element state we compared the solver-supplied strain with the exact
left logarithmic strain $\tfrac12\ln\bm B$ and compared the
\texttt{USER01} Cauchy stress with the same final energy evaluated from
$\bm B=\bm F\bm F^T$. The maximum absolute strain differences were
$2.4832\times10^{-4}$ (moderate; maximum left strain $0.104$) and
$6.4440\times10^{-3}$ (strong; maximum left strain $0.307$). The maximum stress
differences were $0.0647$ and $0.5102$~MPa, against peak reference stresses of
$3.41$ and $11.7$~MPa. The public archive contains the deck generator,
instrumented final material library, traces, and the summary in
\texttt{summary.json}.

As a control, \texttt{f\_based/} records an \texttt{Ismstr=10} variant in
which the routine reads the deformation gradient fields \texttt{FPS} and
constructs $\bm B$ directly. That variant matches the exact stress to
$1.6459\times10^{-10}$~MPa. The reported impact results were generated with the
final \texttt{Ismstr=4} interface and were not rerun with the optional
\texttt{FPS} variant.

From the repository root, replay the third row of Table S5 with:

```sh
s=final_manuscript/nonproportional_strain
python "$s/analyze_trace.py" --case "$s/f_based/strong10" --fps
```

The `--fps` option checks all nine deformation-gradient components and
reports the stress difference without interpreting EPS as logarithmic strain.
