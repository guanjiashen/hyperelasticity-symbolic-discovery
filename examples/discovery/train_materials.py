"""Train the six Figure 2 fits on CPU and retain the split, starts and selection history."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np
import sklearn
import torch

from paths import ROOT, FIGURE2
sys.path.insert(0, str(ROOT / "src/nn_invariant"))
from postprocess.loss_function import stress_loss
from preprocess.prepare_mode_dataset_invariant import load_mode_data
from preprocess.tools import split_mode_indices, to_tensor
from solver.network_invariant import FFBPNetworkInvariant, set_optimizer
from solver.stress_invariant import compute_norminal_stress_invariant as stress
from solver.train_validate import train_validate_stress

# Input directory, hidden width, learning rate, outer calls, initial seed.
DESIGN = {
    "mooney_rivlin": (None, 3, .2, 200, 42),
    "arruda_boyce": (None, 3, .2, 200, 8),
    "treloar": ("Treloar_1944", 12, .2, 300, 42),
    "yohsuke": ("Yohsuke_2011", 8, .2, 300, 42),
    "brain": ("Budday_2017_brain_CX", 8, .1, 400, 42),
    "silicone": ("Meunier_2008", 8, .2, 400, 42),
}
RECORDS = ROOT / "data/training_records"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reference(case, width):
    if case == "mooney_rivlin":
        w = json.loads((FIGURE2 / "mooney_rivlin_neural.json").read_text())["network"]["weights"]
        return dict(zip(("hidden.weight", "hidden.bias", "output.weight", "output.bias"),
                        (w["hidden"], w["hidden_bias"], [w["output"]], [w["output_bias"]])))
    if case == "arruda_boyce":
        lines = (RECORDS / "ab_workflow/ffbp_weights.txt").read_text().splitlines()
        def block(key, n):
            i = lines.index(key) + 1
            return np.fromstring(" ".join(lines[i:i+n]), sep=" ")
        return {"hidden.weight": block("hidden_weights", width).reshape(width, 2),
                "hidden.bias": block("hidden_bias", width),
                "output.weight": block("output_weights", width).reshape(1, width),
                "output.bias": block("output_bias", 1)}
    names = {"treloar": "treloar_ffbp", "yohsuke": "yohsuke_ffbp",
             "brain": "brain_flow", "silicone": "silicone_ffbp"}
    return torch.load(RECORDS / names[case] / "ffbp_model.pt", map_location="cpu", weights_only=True)


def dataset(case):
    name = DESIGN[case][0]
    if name is None:
        source = FIGURE2 / "fig2_benchmarks.json"
        paths = json.loads(source.read_text())[case]["data"]
        # The original reader adds a reference state before the 40 synthetic rows.
        raw = {mode: {k: np.asarray([a[0], *a], dtype=np.float32) for k, a in paths[mode].items()}
               for mode in ("UT", "PS", "ET")}
        files = [source]
    else:
        modes = ("UT", "UC", "SS", "SN") if case == "brain" else ("UT", "PS", "ET")
        files = [ROOT / "data/experimental" / name / mode / "stress_stretch.txt" for mode in modes]
        raw = {mode: load_mode_data(mode, path) for mode, path in zip(modes, files)}
    hashes = {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    tensors, indices = {}, {}
    for mode, values in raw.items():
        tensors[mode], indices[mode] = {}, {}
        arrays = split_mode_indices(len(values["stretch"]), 42)
        for key, idx in zip(("train", "val", "test"), arrays):
            indices[mode][key] = idx.tolist()
            tensors[mode][key + "_stretch"] = to_tensor(values["stretch"][idx]).reshape(-1, 1).requires_grad_(True)
            tensors[mode][key + "_stress"] = to_tensor(values["stress"][idx]).reshape(-1, 1)
    return tensors, indices, hashes


def train(case, output, seed, lr, epochs):
    width = DESIGN[case][1]
    torch.manual_seed(seed)
    np.random.seed(42)
    tensors, splits, sources = dataset(case)
    model = FFBPNetworkInvariant(hidden_neurons=width, activation="softplus")
    initial = {k: v.tolist() for k, v in model.state_dict().items()}
    optimizer = set_optimizer(model, learning_rate=lr, lbfgs_max_iter=30, lbfgs_history_size=50)
    with contextlib.redirect_stdout(io.StringIO()):
        losses, validation, best = train_validate_stress(model, optimizer, tensors, torch.device("cpu"),
                                                        stress, epochs=epochs, print_every=epochs)
    selected = int(np.argmin(validation)) + 1
    test = stress_loss(model, tensors, "test", stress)
    archive = reference(case, width)
    state = model.state_dict()
    errors = {k: float(np.max(np.abs(w.numpy().astype(float) - np.asarray(archive[k], dtype=float))))
              for k, w in state.items()}
    record = dict(case=case, source_sha256=sources, training="new CPU rerun", split_seed=42,
                  split_indices=splits, initialization_seed=seed, initial_state=initial, width=width,
                  hidden_layers=1, activation="softplus", optimizer="LBFGS", line_search="strong_wolfe",
                  learning_rate=lr, history_size=50, max_iter=30, stopping="fixed outer-call budget",
                  epochs=epochs, selected_epoch=selected, best_validation_mse=best, test_mse=test,
                  final_step_training_loss=losses[-1], weight_max_abs_error=errors,
                  exact_checkpoint_match=max(errors.values()) == 0,
                  versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                sklearn=sklearn.__version__))
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "training.json", record)
    dump(output / "ffbp_model.json", dict(hidden_neurons=width, hidden_layers=[width], activation="softplus"))
    torch.save(state, output / "ffbp_model.pt")
    with (output / "losses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lbfgs_step_loss", "validation_mse"])
        writer.writerows(zip(range(1, epochs + 1), losses, validation))
    print(case, seed, lr, selected, best, test, max(errors.values()), flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=DESIGN, action="append")
    parser.add_argument("--output", type=Path, default=ROOT / "build/retraining")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--ab-starts", action="store_true", help="Repeat all 12 Arruda–Boyce starts")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for case in args.case or DESIGN:
        _, _, lr, epochs, seed = DESIGN[case]
        dest = args.output / case
        if case == "arruda_boyce" and args.ab_starts:
            starts = [train(case, dest / f"seed_{s}", s, args.learning_rate or lr, args.epochs or epochs)
                      for s in range(12)]
            winner = min(starts, key=lambda x: x["final_step_training_loss"])
            dump(dest / "selection.json", {"criterion": "minimum final step training loss",
                                           "initialization_seed": winner["initialization_seed"]})
        else:
            train(case, dest, seed, args.learning_rate or lr, args.epochs or epochs)
