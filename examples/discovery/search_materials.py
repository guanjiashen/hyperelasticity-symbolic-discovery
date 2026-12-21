"""Repeat the five non-silicone primary PySR searches with the Figure 2 samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from paths import FIGURE2, ROOT

# File, iterations, maximum nodes, energy weight, allow division.
CASES = {
    "mooney_rivlin": ("mr_nn.csv", 80, 18, 1., False),
    "arruda_boyce": ("ab_nn.csv", 80, 18, 1., False),
    "treloar": ("treloar_nn.csv", 200, 16, .1, True),
    "yohsuke": ("yohsuke_nn.csv", 180, 12, .1, True),
    "brain": ("brain_nn.csv", 180, 12, .1, False),
}


def search(case, output):
    os.environ.update(JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0, str(ROOT / "src/nn_invariant/Symbolic_Regression"))
    from types import SimpleNamespace
    import numpy as np
    from modules.fitting import _build_combined_loss_function, build_stress_dataset
    from modules.experimental_prediction import normalize_expression_to_zero_initial_state
    from pysr import PySRRegressor
    from juliacall import Main

    source, iterations, nodes, energy_weight, division = CASES[case]
    data = np.genfromtxt(FIGURE2 / source, delimiter=",", names=True)
    settings = SimpleNamespace(feature_space="invariants", energy_loss_weight=energy_weight,
                               stress_loss_weight=1.)
    loss = _build_combined_loss_function(settings, build_stress_dataset(data, "invariants"))
    folder = output / case
    folder.mkdir(parents=True, exist_ok=False)
    model = PySRRegressor(model_selection="best", population_size=60, populations=12,
                           tournament_selection_n=10, binary_operators=["+", "-", "*"] + ["/"] * division,
                           unary_operators=["square"], niterations=iterations, maxsize=nodes,
                           random_state=42, deterministic=True, parallelism="serial",
                           verbosity=0, progress=False, loss_function=loss,
                           output_directory=str(folder), run_id="backend")
    model.fit(np.column_stack([data["I1"], data["I2"]]), data["energy"], variable_names=["I1", "I2"])
    best = model.get_best()
    selected = str(model.sympy())
    expression = normalize_expression_to_zero_initial_state(selected, "invariants")["normalized_expression"]
    reference = "fig2_benchmarks.json" if energy_weight == 1. else "fig3_experiments.json"
    original = json.loads((FIGURE2 / reference).read_text())[case]["raw_expression"]
    record = dict(case=case, seed=42, iterations=iterations, maxsize=nodes, samples=len(data),
                  energy_weight=energy_weight, stress_weight=1., division=division,
                  input_sha256=hashlib.sha256((FIGURE2 / source).read_bytes()).hexdigest(),
                  julia=str(Main.seval("string(VERSION)")),
                  symbolic_regression_jl=str(Main.seval("string(Base.pkgversion(SymbolicRegression))")),
                  raw_tree=str(best["equation"]), loss=float(best["loss"]), complexity=int(best["complexity"]),
                  raw_expression=selected, normalized_expression=str(expression), original=original,
                  expression_matches=str(expression) == original)
    model.equations_[["equation", "loss", "complexity", "score", "sympy_format"]].to_csv(
        folder / "hof.csv", index=False)
    (folder / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    print(case, record["expression_matches"], expression, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--output", type=Path, default=ROOT / "build/search/materials")
    args = parser.parse_args()
    if args.case:
        search(args.case, args.output.resolve())
    else:
        for name in CASES:
            subprocess.run([sys.executable, Path(__file__).resolve(), "--case", name,
                            "--output", args.output], check=True)
