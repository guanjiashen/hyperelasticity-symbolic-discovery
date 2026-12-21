"""Rerun the 245 clean and 20 noisy PySR searches from the original NN grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from paths import ROOT, FIGURE3


def read_archive(name):
    return json.loads(gzip.decompress((FIGURE3 / name).read_bytes()))


def search_batch(job):
    index, workers, output = job
    os.environ.update(JULIA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.path.insert(0, str(ROOT / "src/nn_invariant/Symbolic_Regression"))
    import numpy as np
    from modules.fitting import build_stress_dataset, _build_combined_loss_function
    from pysr import PySRRegressor
    from juliacall import Main

    samples = read_archive("search_inputs.json.gz")
    rows = read_archive("summary.json.gz")["runs"]
    if len(samples) != 265 or set(samples) != {r["run_id"] for r in rows}:
        raise ValueError("Incomplete MR input archive")
    common = None
    settings = SimpleNamespace(feature_space="invariants", energy_loss_weight=1., stress_loss_weight=1.)
    for row in rows[index::workers]:
        rid = row["run_id"]
        folder = output / rid
        folder.mkdir(parents=True, exist_ok=True)
        result = folder / "selection.json"
        if result.exists():
            continue
        data = np.genfromtxt(io.StringIO(samples[rid]), delimiter=",", names=True)
        seed = row["seeds"]["pysr_seed"]
        if len(data) != 48 or seed != 4200 + row["replicate_id"]:
            raise ValueError(rid)
        text = _build_combined_loss_function(settings, build_stress_dataset(data, "invariants"))
        # All 265 cases have the same grid, stress factors and loss weights.
        # Keep the compiled loss function within one serial process and replace
        # its complete target vector before creating a new estimator.
        prefix, suffix = text.split("const SYMBOLIC_STRESS_TARGET = ")
        values, remaining = suffix.split("\n", 1)
        if common is None:
            common = (prefix, remaining)
            loss = text
        else:
            if common != (prefix, remaining):
                raise ValueError("Unexpected change in stress grid or loss")
            Main.seval("SYMBOLIC_STRESS_TARGET .= " + values)
            loss = "combined_energy_stress_loss"
        model = PySRRegressor(model_selection="best", niterations=80, maxsize=18,
                               population_size=60, populations=12, tournament_selection_n=10,
                               binary_operators=["+", "-", "*"], unary_operators=["square"],
                               random_state=seed, deterministic=True, parallelism="serial",
                               verbosity=0, progress=False, loss_function=loss,
                               output_directory=str(folder), run_id="backend")
        started = time.monotonic()
        model.fit(np.column_stack([data["I1"], data["I2"]]), data["energy"], variable_names=["I1", "I2"])
        best = model.get_best()
        actual = str(model.sympy())
        record = dict(run_id=rid, seed=seed, raw_expression=actual,
                      input_sha256=hashlib.sha256(samples[rid].encode()).hexdigest(),
                      raw_tree=str(best["equation"]), loss=float(best["loss"]),
                      complexity=int(best["complexity"]), seconds=time.monotonic()-started,
                      expression_matches=actual == row["raw_expression"])
        model.equations_[["equation", "loss", "complexity", "score", "sympy_format"]].to_csv(
            folder / "hof.csv", index=False)
        result.with_suffix(".tmp").write_text(json.dumps(record, indent=2) + "\n")
        result.with_suffix(".tmp").replace(result)
        print(rid, record["expression_matches"], round(record["seconds"], 2), actual, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "build/search/mr")
    args = parser.parse_args()
    if not 1 <= args.workers <= 265:
        parser.error("Choose 1 to 265 workers")
    jobs = [(i, args.workers, args.output.resolve()) for i in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(search_batch, jobs))
    records = [json.loads((args.output / row["run_id"] / "selection.json").read_text())
               for row in read_archive("summary.json.gz")["runs"]]
    print("Exact selected expressions:", sum(r["expression_matches"] for r in records), "/", len(records))
