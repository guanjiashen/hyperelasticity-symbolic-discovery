# Final training records

This directory archives the final-used neural-training artifacts that could
be recovered for the six cases in Figs. 2–4.  The architectures, target
counts, loss weights, operator sets, search budgets and coefficient-fit
tolerances are summarized in the SI; the frozen samples and predictions are
under [`../figure_data/current`](../figure_data/current).

## Recovered final-used records

- `ab_workflow/` — the final Arruda–Boyce workflow: the Softplus architecture
  (`h = 3`), final weights, loss curve, multi-start seed selection (the
  selected initialization is seed 8), PySR fit/simplification records and
  predictions.  The final weights agree with
  `figure_data/current/figure2/ffbp_weights.txt`.
- `silicone_ffbp/` — the final silicone Softplus checkpoint (`h = 8`) and
  architecture file.  The training used seed 42, a 70/15/15 split, and the
  stress-based L-BFGS protocol with validation-selected checkpointing
  described in the SI.  The checkpoint reproduces the frozen
  `figure_data/current/figure2/experiment_predictions.csv` records.
- `brain_flow/` — the final brain architecture and loss/prediction records.
  The final checkpoint weights were not preserved; the final frozen stress
  predictions are `figure_data/current/figure2/brain_nn.csv`.
- The final Mooney–Rivlin network weights and seed are stored with the other
  frozen Figure 2 data in
  `figure_data/current/figure2/mooney_rivlin_neural.json`.

## Historical gap

The final-used checkpoints for the rubber, gel and brain networks, together
with their original split, initialization and stopping records, were not
preserved in the discovery workspace.  Their final architectures and target
counts are in SI Table S1, and their final frozen predictions are
`figure_data/current/figure2/treloar_nn.csv`,
`figure_data/current/figure2/yohsuke_nn.csv` and
`figure_data/current/figure2/brain_nn.csv`.  The recovered final-used
checkpoints above are the records that were still available; the earlier
record gap is not filled by retraining.
