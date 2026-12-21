# Neural training and symbolic discovery

This source trains invariant-based hyperelastic neural energies from UT, PS,
ET and optional additional loading paths, then discovers explicit energies.
Run from the repository root using the Python environment in the root README.

```sh
python src/nn_invariant/main.py --help
python src/nn_invariant/Symbolic_Regression/nn_to_symbolic.py --help
```

`run_train.sh` and `run_symbolic.sh` forward arguments to those respective
entry points. Set `PYTHON` to select an interpreter. Neither wrapper runs a
finite-element solver. Generated-code FE results and source are under
`final_manuscript/`.

For example, train from the included Meunier tensile subsets:

```sh
NN_INVARIANT_OUTPUT_DIR=build/meunier-discovery \
python src/nn_invariant/main.py --train-mode stress --hidden-layers 8 \
  --activation softplus --optimizer lbfgs --random-seed 42 \
  --ut-dataset data/experimental/Meunier_2008/UT/stress_stretch.txt \
  --ps-dataset data/experimental/Meunier_2008/PS/stress_stretch.txt \
  --et-dataset data/experimental/Meunier_2008/ET/stress_stretch.txt
```

Use the manuscript's hyperparameter table when reproducing a particular fit.
`--hidden-layers` selects arbitrary hidden widths; `--hidden-neurons` retains
the single-layer CLI. `--use-synthetic-data` selects analytical training data;
the CLI lists model parameters and stretch ranges. Training outputs include
the checkpoint, architecture, predictions and loss curves. Symbolic outputs
include the selected energy, diagnostic tables and material-package JSON.
The generated-code interface accepts its `constitutive.isochoric_energy`.

PySR requires Julia. Rediscovery is stochastic and need not recover an
identical energy. For fixed FE reproduction use the final specimen and neural
configurations under `final_manuscript/` and the final Figure 2–4 data under
`data/figure_data/current/`. The two solver networks are in
`src/neural_models/`. The [six training records](../../data/training_records/)
link to the discovery weights. Use the [search environment](../../REPRODUCING.md#training-and-symbolic-search)
for the Julia stage.
