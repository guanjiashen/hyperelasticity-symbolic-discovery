"""Rerun the matched Figure 7A CalculiX jobs and compare solver completion."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
from subprocess import STDOUT, run


HERE = Path(__file__).resolve().parent
COARSE = HERE.parent / "calculix_perforated/inputs/coarse"
DECKS = {"SR": COARSE / "job.inp", "NN8": HERE / "fe/nn8_job.inp"}
THREAD_SETTINGS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "CCX_NPROC", "CCX_NPROC_RESULTS", "CCX_NPROC_STIFFNESS", "NUMBER_OF_CPUS")


def compare_decks():
    sr = DECKS["SR"].read_text(encoding="utf-8").splitlines()
    nn = DECKS["NN8"].read_text(encoding="utf-8").splitlines()
    substitutions = {
        "perforated_full: NN8;": "perforated_full: SR;",
        "USER_NN8_NATIVE": "USER_SR_NATIVE",
        "2,33.209451430092209": "1,33.209451430092209",
    }
    for previous, replacement in substitutions.items():
        nn = [line.replace(previous, replacement) for line in nn]
    if sr != nn:
        raise RuntimeError("The archived job inputs differ beyond the material selector and heading")


def run_case(solver, model, folder, fallback_status):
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
    rows = [line.split() for line in status.read_text().splitlines()[2:] if line.strip()]
    accepted = [row for row in rows if len(row) == 7 and "U" not in row[2]]
    if not accepted:
        raise RuntimeError(f"No accepted increments, see {folder / 'stdout.log'}")
    output = (folder / "stdout.log").read_text(errors="replace")
    record = {"returncode": command.returncode, "accepted_increments": len(accepted),
              "last_accepted_time_s": float(accepted[-1][5]),
              "Newton_updates_all_attempts": sum(int(row[3]) for row in rows),
              "completed": command.returncode == 0 and "Job finished" in output}
    (folder / "summary.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record, all(record[key] == fallback_status[key] for key in record if key != "returncode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True, help="linked native CalculiX executable")
    parser.add_argument("--work", type=Path, required=True, help="new work directory")
    parser.add_argument("--model", choices=DECKS, action="append", help="one or both models (default both)")
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    compare_decks()
    summary = json.loads((HERE / "fe/summary.json").read_text(encoding="utf-8"))
    reference = {row["model"]: row for row in summary["models"]}
    actual_mesh = hashlib.sha256((COARSE / "mesh.inp").read_bytes()).hexdigest()
    if any(actual_mesh != row["mesh_inp_sha256"] for row in reference.values()):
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
