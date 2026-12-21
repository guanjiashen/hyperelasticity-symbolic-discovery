"""Check the CPU reruns, all 12 starts and the complete Figure 2 sampling interface."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from paths import FIGURE2, ROOT
from search_materials import CASES
from train_materials import (DESIGN, RECORDS, FFBPNetworkInvariant, dataset,
                             reference, stress, stress_loss)

sys.path.insert(0, str(ROOT / "src/nn_invariant/Symbolic_Regression"))
from modules.exporting import evaluate_energy_loadcases

BUNDLE = ROOT / "data/reproduction"
MODES = {1: "UT", 2: "PS", 3: "ET", 4: "UC", 5: "SS", 6: "SN"}


def validate(folder, case, seed):
    record = json.loads((folder / "training.json").read_text())
    _, width, lr, epochs, chosen = DESIGN[case]
    torch.manual_seed(seed)
    tensors, splits, sources = dataset(case)
    model = FFBPNetworkInvariant(hidden_neurons=width, activation="softplus")
    history = np.loadtxt(folder / "losses.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(history[:, 0], np.arange(1, epochs+1))
    if not np.isfinite(history).all():
        raise ValueError(f"Invalid history for {folder}")
    state = torch.load(folder / "ffbp_model.pt", map_location="cpu", weights_only=True)
    initial = {k: v.tolist() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    target = reference(case, width)
    errors = {k: float(np.max(np.abs(v.numpy().astype(float) - np.asarray(target[k], dtype=float))))
              for k, v in state.items()}
    match = max(errors.values()) == 0
    expected = dict(case=case, initialization_seed=seed, split_seed=42, learning_rate=lr,
                    width=width, epochs=epochs, initial_state=initial, split_indices=splits,
                    source_sha256=sources, selected_epoch=int(np.argmin(history[:, 2]))+1,
                    best_validation_mse=history[:, 2].min(), final_step_training_loss=history[-1, 1],
                    weight_max_abs_error=errors, exact_checkpoint_match=match)
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"{folder}: invalid {key}")
    for subset, field in (("test", "test_mse"), ("val", "best_validation_mse")):
        np.testing.assert_allclose(stress_loss(model, tensors, subset, stress), record[field],
                                   rtol=1e-7, atol=1e-12)
    if seed == chosen and not match:
        raise ValueError(f"{case}: checkpoint differs from the published fit")
    return history[-1, 1], history[-1, 2], record["test_mse"]


def sampling(folder, case):
    name = "nn_loadcase_samples.csv" if case == "silicone" else CASES[case][0]
    data = np.genfromtxt(FIGURE2 / name, delimiter=",", names=True)
    modes = np.array([MODES[i] for i in data["mode_id"]])
    actual = evaluate_energy_loadcases(folder / "ffbp_model.pt", modes, data["stretch"], 4096, True)
    for column in ("lambda1", "lambda2", "lambda3", "I1", "I2", "energy",
                   "nominal_stress", "stress_factor", "dwd_i2_factor"):
        np.testing.assert_array_equal(actual[column.lower()], data[column], err_msg=f"{case}: {column}")
    return len(data)


def check(training, starts):
    torch.set_num_threads(1)
    total = 0
    for case, (*_, seed) in DESIGN.items():
        validate(training / case, case, seed)
        total += sampling(training / case, case)
    if total != 480:
        raise ValueError(f"Unexpected sampling grid size {total}")
    lines = (RECORDS / "ab_workflow/seed_selection.txt").read_text().splitlines()
    values = []
    for seed in range(12):
        loss, val, test = validate(starts / f"seed_{seed}", "arruda_boyce", seed)
        line = f"init_seed={seed} train={loss:.6f} val={val:.6f} test={test:.6f}"
        if lines[seed] != line:
            raise ValueError(f"Start {seed} differs from the six-decimal archive: {line}")
        values.append(loss)
    winner = json.loads((starts / "selection.json").read_text())["initialization_seed"]
    if winner != np.argmin(values) or winner != DESIGN["arruda_boyce"][-1]:
        raise ValueError("Arruda-Boyce initialization mismatch")
    print(f"Six checkpoints and {total} neural samples match exactly. All 12 starts verified, seed {winner} wins.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=BUNDLE / "training")
    parser.add_argument("--ab-starts", type=Path, default=BUNDLE / "ab_starts")
    args = parser.parse_args()
    check(args.training, args.ab_starts)
