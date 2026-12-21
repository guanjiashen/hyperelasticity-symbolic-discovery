"""Compare the full PySR rerun with the published selections and candidate tables."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

from paths import ROOT, FIGURE2, FIGURE3
from run_silicone_search import DESIGN, DESIGN_FILE
from search_materials import CASES
from search_mr_grid import read_archive

sys.path.insert(0, str(ROOT / "src/nn_invariant/Symbolic_Regression"))
from modules.experimental_prediction import normalize_expression_to_zero_initial_state

BUNDLE = ROOT / "data/reproduction/searches.json.gz"
COLUMNS = ("complexity", "loss", "equation", "score", "sympy_format")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def read_run(root, group, name):
    folder = root / group / name
    entry = dict(selection=load(folder / "selection.json"),
                 hof=(folder / "hof.csv").read_bytes().decode())
    if group == "silicone":
        entry["provenance"] = load(folder / "provenance.json")
    return entry


def check_rows(name, entry):
    selection = entry["selection"]
    rows = list(csv.DictReader(io.StringIO(entry["hof"])))
    chosen = [r for r in rows if r["equation"] == selection["raw_tree"]]
    if len(chosen) != 1:
        raise ValueError(f"{name}: selected tree missing or ambiguous")
    row = chosen[0]
    if (int(row["complexity"]) != selection.get("complexity", selection.get("selected_complexity"))
            or float(row["loss"]) != selection["loss"]
            or row["sympy_format"] != selection["raw_expression"]):
        raise ValueError(f"{name}: selection differs from candidate table")
    return rows


def require(obj, name, **expected):
    for k, value in expected.items():
        if obj[k] != value:
            raise ValueError(f"{name}: {k} differs. Expected {value}, obtained {obj[k]}")


def check(work=None):
    samples = read_archive("search_inputs.json.gz")
    grid = {row["run_id"]: row for row in read_archive("summary.json.gz")["runs"]}
    historical = load(FIGURE3 / "frontier_sha256.json")
    silicone = {f"{group}_seed_{seed}": (seed, budget)
                for group, budget in DESIGN["searches"].items() for seed in DESIGN["seeds"]}
    if len(grid) != 265 or grid.keys() != samples.keys() or grid.keys() != historical.keys():
        raise ValueError("Unexpected Mooney-Rivlin run index")
    groups = {"materials": CASES, "silicone": silicone, "mr": grid}
    if work is None:
        records = json.loads(gzip.decompress(BUNDLE.read_bytes()))
    else:
        records = {g: {key: read_run(work, g, key) for key in cases} for g, cases in groups.items()}
    total = 0
    for group, cases in groups.items():
        if records[group].keys() != cases.keys():
            raise ValueError(f"Incomplete {group} searches")
        for name, item in cases.items():
            entry = records[group][name]
            record = entry["selection"]
            rows = check_rows(name, entry)
            total += len(rows)
            if group == "mr":
                require(record, name, run_id=name, seed=item["seeds"]["pysr_seed"],
                        raw_expression=item["raw_expression"], input_sha256=sha(samples[name].encode()))
                # Historical CSVs include an extra callable representation.
                values = [[r[c] for c in COLUMNS] for r in rows]
                if sha(json.dumps(values, separators=(",", ":")).encode()) != historical[name]:
                    raise ValueError(f"{name}: candidate table differs")
            elif group == "silicone":
                seed, budget = item
                require(entry["provenance"], name, seed=seed, budget=budget,
                        design_sha256=sha(DESIGN_FILE.read_bytes()),
                        input_sha256=sha((ROOT / DESIGN["input"]).read_bytes()))
                archived = DESIGN_FILE.parent / name
                old = load(archived / "selection.json")
                require(record, name, **{k: old[k] for k in
                        ("selected_complexity", "loss", "raw_tree", "raw_expression")})
                if entry["hof"].encode() != (archived / "hof.csv").read_bytes():
                    raise ValueError(f"{name}: candidate table differs")
            else:
                source, iterations, maxsize, energy, division = item
                ref = "fig2_benchmarks.json" if energy == 1 else "fig3_experiments.json"
                expected = load(FIGURE2 / ref)[name]["raw_expression"]
                normalized = normalize_expression_to_zero_initial_state(record["raw_expression"], "invariants")
                if str(normalized["normalized_expression"]) != expected:
                    raise ValueError(f"{name}: expression differs after reference shift")
                require(record, name, case=name, seed=42, iterations=iterations, maxsize=maxsize,
                        division=division, energy_weight=energy, stress_weight=1.,
                        input_sha256=sha((FIGURE2 / source).read_bytes()), normalized_expression=expected)
    print(f"280 selections and {total} candidate rows verified. All 265 MR and 10 silicone frontiers match.")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="New search outputs with materials, silicone and mr subfolders")
    parser.add_argument("--output", type=Path, help="Write a compressed copy of the verified search records")
    args = parser.parse_args()
    results = check(args.work)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(results, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        args.output.write_bytes(gzip.compress(payload, mtime=0))
