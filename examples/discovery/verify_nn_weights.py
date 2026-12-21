"""Replay the three archived Figure 2 networks with NumPy and CPU PyTorch."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


DATA = Path(__file__).resolve().parents[2] / "data"
# Directory, frozen targets, hidden width, and mode IDs in export order.
CASES = (
    ("treloar_ffbp", "treloar_nn.csv", 12, (1, 2, 3)),
    ("yohsuke_ffbp", "yohsuke_nn.csv", 8, (1, 2, 3)),
    ("brain_flow", "brain_nn.csv", 8, (1, 4, 5)),
)


def load_weights(folder, width):
    """Require the original text export and the checkpoint to agree exactly."""
    arch = json.loads((folder / "ffbp_model.json").read_text(encoding="utf-8"))
    if (arch["activation"] != "softplus" or arch["hidden_neurons"] != width
            or arch.get("hidden_layers", [width]) != [width]):
        raise ValueError(f"Unexpected architecture in {folder.name}")

    state = torch.load(folder / "ffbp_model.pt", map_location="cpu", weights_only=True)
    lines = (folder / "ffbp_weights.txt").read_text(encoding="utf-8").splitlines()
    if int(lines[lines.index("hidden_neurons") + 1]) != width:
        raise ValueError(f"Invalid hidden width in {folder.name}")
    shapes = {
        "hidden.weight": ("hidden_weights", (width, 2)),
        "hidden.bias": ("hidden_bias", (width,)),
        "output.weight": ("output_weights", (1, width)),
        "output.bias": ("output_bias", (1,)),
    }
    if set(state) != set(shapes):
        raise ValueError(f"Unexpected checkpoint keys in {folder.name}")
    for key, (label, shape) in shapes.items():
        start = lines.index(label) + 1
        count = 1 if key == "output.bias" else width
        values = [float(x) for line in lines[start:start + count] for x in line.split()]
        expected = np.array(values, dtype=np.float32).reshape(shape)
        if state[key].dtype != torch.float32 or not np.isfinite(expected).all():
            raise ValueError(f"Invalid parameter {key} in {folder.name}")
        np.testing.assert_array_equal(state[key].numpy(), expected, err_msg=key)
    return state


def verify(name, filename, width, modes):
    weights = load_weights(DATA / "training_records" / name, width)
    rows = np.genfromtxt(DATA / "figure_data" / "current" / "figure2" / filename,
                         delimiter=",", names=True)
    np.testing.assert_array_equal(rows["mode_id"], np.repeat(modes, 32))

    def energy(x):
        hidden = F.softplus(F.linear(x, weights["hidden.weight"], weights["hidden.bias"]))
        return F.linear(hidden, weights["output.weight"], weights["output.bias"]).flatten()

    # Match the original float32 forward/gradient batches and float64 shift.
    reference = energy(torch.tensor([[3., 3.]], dtype=torch.float32)).item()
    predicted_energy = np.empty(len(rows))
    predicted_stress = np.empty(len(rows))
    for mode in modes:
        mask = rows["mode_id"] == mode
        path = rows[mask]
        x = torch.tensor(np.column_stack((path["I1"], path["I2"])),
                         dtype=torch.float32, requires_grad=True)
        psi = energy(x)
        grad, = torch.autograd.grad(psi, x, grad_outputs=torch.ones_like(psi))
        d1, d2 = grad.double().numpy().T
        predicted_energy[mask] = psi.detach().double().numpy() - reference
        predicted_stress[mask] = path["stress_factor"] * (d1 + path["dwd_i2_factor"] * d2)

    for key, prediction in (("energy", predicted_energy), ("nominal_stress", predicted_stress)):
        difference = np.abs(prediction - rows[key])
        print(f"{name} {key} ({len(rows)} states) max absolute difference {difference.max():.10g}")
        np.testing.assert_array_equal(prediction, rows[key], err_msg=f"{name} {key}")


if __name__ == "__main__":
    for case in CASES:
        verify(*case)
