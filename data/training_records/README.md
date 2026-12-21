# Final training records

The final network weights are available for all six cases in Figure 2.
[summary.json](summary.json) lists the files and independent training runs.
The SI describes the architectures, sampling grids and symbolic search settings.

| Material | Hidden width | Weights | Other records |
| --- | ---: | --- | --- |
| Mooney–Rivlin | 3 | [JSON](../figure_data/current/figure2/mooney_rivlin_neural.json) | Seed and baseline curves |
| Arruda–Boyce | 3 | [Text](ab_workflow/ffbp_weights.txt) | [Loss curve, seed selection, predictions and PySR records](ab_workflow/) |
| Vulcanized rubber | 12 | [PyTorch](treloar_ffbp/ffbp_model.pt) · [Text](treloar_ffbp/ffbp_weights.txt) | [Targets in MPa](../figure_data/current/figure2/treloar_nn.csv) |
| Silicone rubber | 8 | [PyTorch](silicone_ffbp/ffbp_model.pt) | [Predictions in MPa](../figure_data/current/figure2/experiment_predictions.csv) |
| Polymer gel | 8 | [PyTorch](yohsuke_ffbp/ffbp_model.pt) · [Text](yohsuke_ffbp/ffbp_weights.txt) | [Targets in kPa](../figure_data/current/figure2/yohsuke_nn.csv) |
| Brain cortex | 8 | [PyTorch](brain_flow/ffbp_model.pt) · [Text](brain_flow/ffbp_weights.txt) | [Targets in kPa](../figure_data/current/figure2/brain_nn.csv) · [Loss and prediction plots](brain_flow/) |

## Verify the rubber, gel and brain networks

The original sampling metadata identified the three checkpoints in the
training workspace. The corresponding export files match the archived
Figure 2 target CSVs byte for byte.

Run the [verification script](../../examples/discovery/verify_nn_weights.py)
from the repository root with NumPy and PyTorch installed.

```sh
python examples/discovery/verify_nn_weights.py
```

Each directory contains the original PyTorch state dictionary
(`ffbp_model.pt`), architecture (`ffbp_model.json`) and full-precision
text export (`ffbp_weights.txt`). The script compares the text weights and
biases with all four tensors. It then evaluates the Softplus network on
the archived invariant pairs, subtracts the energy at (3, 3) and uses
automatic differentiation and the stored loading factors to compute nominal stress.

Each model has 32 states on each of three paths. The rubber and gel paths
are uniaxial tension, pure shear and equibiaxial tension. The brain paths
are tension, compression and positive simple shear. All 288 energy and
stress pairs matched exactly with CPU evaluation on Linux, PyTorch 2.11.0
and NumPy 2.4.4. The check requires exact equality. Different floating-point
kernels can change the last digits, so the script reports maximum absolute errors.

## Repeated training and selection

The [CPU reruns](../reproduction/training/) include initial weights,
per-mode split indices, optimizer settings, every outer-step training and
validation loss, and the selected checkpoint. The [12 Arruda–Boyce
starts](../reproduction/ab_starts/) reproduce the seed-8 selection.

| Material | Training record | Selected step / total | PySR input |
| --- | --- | ---: | --- |
| Mooney–Rivlin | [Run](../reproduction/training/mooney_rivlin/) | 4 / 200 | [48 states](../figure_data/current/figure2/mr_nn.csv) |
| Arruda–Boyce | [Run](../reproduction/training/arruda_boyce/) | 11 / 200 | [48 states](../figure_data/current/figure2/ab_nn.csv) |
| Vulcanized rubber | [Run](../reproduction/training/treloar/) | 23 / 300 | [96 states](../figure_data/current/figure2/treloar_nn.csv) |
| Silicone rubber | [Run](../reproduction/training/silicone/) | 14 / 400 | [96 states](../figure_data/current/figure2/nn_loadcase_samples.csv) |
| Polymer gel | [Run](../reproduction/training/yohsuke/) | 22 / 300 | [96 states](../figure_data/current/figure2/yohsuke_nn.csv) |
| Brain cortex | [Run](../reproduction/training/brain/) | 11 / 400 | [96 states](../figure_data/current/figure2/brain_nn.csv) |

Run `python examples/discovery/check_training.py` to check all six
networks against the published parameters, compare all 480 samples and
verify the 12 starts. The [training protocol](../../REPRODUCING.md#training-and-symbolic-search)
gives the commands for a new run.
