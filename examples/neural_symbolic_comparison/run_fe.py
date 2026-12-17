"""Rerun the Figure 7 CalculiX jobs with the PySR/quadratic native solver."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
from subprocess import STDOUT, run


HERE = Path(__file__).resolve().parent
COARSE = HERE.parent / "calculix_perforated/inputs/coarse"
DECKS = {"SR": COARSE / "job.inp", "NN8": HERE / "fe/nn8_job.inp",
         "NN4x2": HERE / "fe/nn4x2_job.inp"}
THREAD_SETTINGS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "CCX_NPROC", "CCX_NPROC_RESULTS", "CCX_NPROC_STIFFNESS",
                   "CCX_NPROC_EQUATION_SOLVER", "NUMBER_OF_CPUS")


def compare_decks():
    sr = DECKS["SR"].read_text(encoding="utf-8").splitlines()
    for model, material_id in (("NN8", 2), ("NN4x2", 3)):
        nn = DECKS[model].read_text(encoding="utf-8").splitlines()
        substitutions = {
            f"perforated_full: {model};": "perforated_full: SR;",
            f"USER_{model.upper()}_NATIVE": "USER_SR_NATIVE",
            f"{material_id},33.209451430092209": "1,33.209451430092209",
        }
        for previous, replacement in substitutions.items():
            nn = [line.replace(previous, replacement) for line in nn]
        if sr != nn:
            raise RuntimeError(f"The {model} input differs from SR beyond the material selector and heading")


def read_status(path):
    rows = [line.split() for line in path.read_text().splitlines()[2:] if line.strip()]
    accepted = [row for row in rows if len(row) == 7 and "U" not in row[2]]
    if not accepted:
        raise RuntimeError(f"No accepted increments in {path}")
    return {"accepted_increments": len(accepted), "last_accepted_time_s": float(accepted[-1][5]),
            "Newton_updates_all_attempts": sum(int(row[3]) for row in rows),
            "failed_increment": int(rows[-1][1]) if "U" in rows[-1][2] else None}


def run_case(solver, model, folder, archived):
    folder.mkdir()
    copyfile(DECKS[model], folder / "job.inp")
    copyfile(COARSE / "mesh.inp", folder / "mesh.inp")
    environment = os.environ.copy()
    environment.update(dict.fromkeys(THREAD_SETTINGS, "1"))
    with (folder / "stdout.log").open("w") as stream:
        command = run([str(solver), "-i", "job"], cwd=folder, env=environment,
                      stdout=stream, stderr=STDOUT)
    status = folder / "job.sta"
    if not status.is_file():
        raise RuntimeError(f"No solver status file, see {folder / 'stdout.log'}")
    output = (folder / "stdout.log").read_text(errors="replace")
    record = {"returncode": command.returncode, **read_status(status),
              "completed": command.returncode == 0 and "Job finished" in output}
    (folder / "summary.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record, all(record[key] == archived[key] for key in record if key != "returncode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True, help="native CalculiX executable linked with --energy pysr sources")
    parser.add_argument("--work", type=Path, required=True, help="new work directory")
    parser.add_argument("--model", choices=DECKS, action="append", help="models to rerun (default all three)")
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    compare_decks()
    summary = json.loads((HERE / "fe/summary.json").read_text(encoding="utf-8"))
    reference = {row["model"]: row for row in summary["models"]}
    actual_mesh = hashlib.sha256((COARSE / "mesh.inp").read_bytes()).hexdigest()
    if actual_mesh != summary["mesh"]["sha256"]:
        raise RuntimeError("The shared coarse mesh differs from the archived comparison")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    matches = []
    for model in dict.fromkeys(args.model or DECKS):
        record, matches_archive = run_case(solver, model, work / model.lower(), reference[model])
        print(json.dumps({"model": model, **record, "matches_archived_status": matches_archive}))
        matches.append(matches_archive)
    if not all(matches):
        raise SystemExit("Solver completion or iteration counts differ from the archived run")


if __name__ == "__main__":
    main()
