"""Run the silicone PySR search from the bundled fixed neural samples."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from paths import FIGURE2, OUTPUT, ROOT

DESIGN_FILE = FIGURE2 / "silicone_pysr/design.json"
DESIGN = json.loads(DESIGN_FILE.read_text())
SR_SRC = ROOT / "src/nn_invariant/Symbolic_Regression"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_one(group, seed, output):
    os.environ.update(JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0, str(SR_SRC))
    import numpy as np
    from modules.fitting import _build_combined_loss_function, build_stress_dataset
    from pysr import PySRRegressor
    from juliacall import Main

    run = output / f"{group}_seed_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    path = ROOT / DESIGN["input"]
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    if len(data) != DESIGN["rows"] or any(np.sum(data["mode_id"] == i) != 32 for i in (1, 2, 3)):
        raise ValueError("Unexpected neural target grid.")
    features = np.column_stack([data[k] for k in DESIGN["features"]])
    args = SimpleNamespace(**{k:DESIGN[k] for k in ("energy_loss_weight","stress_loss_weight")},
                           feature_space="invariants")
    loss = _build_combined_loss_function(args, build_stress_dataset(data, "invariants"))
    budget = DESIGN["searches"][group]
    model = PySRRegressor(
        **{k: DESIGN[k] for k in ("model_selection", "population_size", "populations",
                                  "tournament_selection_n", "binary_operators",
                                  "unary_operators", "deterministic", "parallelism")},
        niterations=budget["iterations"], maxsize=budget["maxsize"], random_state=seed,
        verbosity=0, progress=False, loss_function=loss, output_directory=str(run), run_id="backend",
    )
    provenance = {
        "python": sys.version, "versions": {x: version(x) for x in ("pysr","juliacall","numpy","sympy")},
        "julia": str(Main.seval("string(VERSION)")),
        "symbolic_regression_jl": str(Main.seval("string(Base.pkgversion(SymbolicRegression))")),
        "design_sha256": sha256(DESIGN_FILE), "input_sha256": sha256(path),
        "worker_sha256": sha256(Path(__file__)), "loss_builder_sha256": sha256(SR_SRC/"modules/fitting.py"),
        "seed": seed, "budget": budget, "start_epoch": time.time(),
    }
    write(run/"provenance.json", provenance)
    start = time.monotonic()
    model.fit(features, data[DESIGN["energy_target"]], variable_names=DESIGN["features"])
    best = model.get_best()
    cols = ["equation", "complexity", "loss", "score", "sympy_format"]
    model.equations_[cols].to_csv(run/"hof.csv", index=False)
    write(run/"selection.json", {"selected_complexity": int(best["complexity"]),
                                  "raw_expression": str(best["sympy_format"]),
                                  "raw_tree": str(best["equation"]), "loss": float(best["loss"]),
                                  "fit_seconds": time.monotonic()-start, "finished_epoch": time.time()})


def launch(job):
    group, seed, output = job
    run = output / f"{group}_seed_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run/"selection.json").exists():
        return 0
    with (run/"search.log").open("a") as log:
        return subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()),
                               "--group", group, "--seed", str(seed), "--output", str(output)],
                              stdout=log, stderr=log).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=DESIGN["searches"])
    parser.add_argument("--seed", type=int, choices=DESIGN["seeds"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT / "silicone_pysr")
    opt = parser.parse_args()
    output = opt.output.resolve()
    if opt.group and opt.seed is not None:
        run_one(opt.group, opt.seed, output)
    elif opt.group or opt.seed is not None:
        parser.error("--group and --seed go together")
    else:
        jobs = [(group, seed, output) for group in DESIGN["searches"] for seed in DESIGN["seeds"]]
        with ThreadPoolExecutor(max_workers=opt.workers) as pool:
            codes = list(pool.map(launch, jobs))
        print(dict(zip((f"{g}/{s}" for g, s, _ in jobs), codes)), flush=True)
        sys.exit(int(any(codes)))
