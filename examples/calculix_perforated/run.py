"""Run a perforated-specimen case with the native CalculiX SR user material."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from subprocess import STDOUT, run
from time import perf_counter

HERE = Path(__file__).resolve().parent
CASES = {
    "coarse": ("coarse", 200, 0.18),
    "fine": ("fine", 200, 0.18),
    "coarse_half_dt": ("coarse", 400, 0.18),
    "coarse_slower": ("coarse", 200, 0.36),
}
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CCX_NPROC",
    "CCX_NPROC_RESULTS", "CCX_NPROC_STIFFNESS", "NUMBER_OF_CPUS",
)


def run_case(solver, case, work, timeout, states=False, diagnostics=None):
    solver = solver.resolve(strict=True)
    work.mkdir(parents=True, exist_ok=False)
    input_dir = HERE / "inputs" / case
    mesh_case, increments, duration = CASES[case]
    mesh_dir = HERE / "inputs" / mesh_case
    copyfile(input_dir / "job.inp", work / "job.inp")
    copyfile(mesh_dir / "mesh.inp", work / "mesh.inp")
    env = os.environ.copy()
    env.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    if states:
        env["CCX_DYNAMIC_STATE"] = "accepted_states.bin"
    if diagnostics:
        env.update(diagnostics)
    with (work / "stdout.log").open("w") as log:
        start = perf_counter()
        process = run([str(solver), "-i", "job"], cwd=work, env=env,
                      stdout=log, stderr=STDOUT, timeout=timeout)
        wall_seconds = perf_counter() - start
    output = (work / "stdout.log").read_text(errors="replace")
    status_log = work / "job.sta"
    rows = [line.split() for line in status_log.read_text().splitlines()[2:]] if status_log.exists() else []
    accepted = [row for row in rows if len(row) == 7 and "U" not in row[2]]
    final_time = float(accepted[-1][5]) if accepted else None
    record = {"case": case, "threads": 1, "wall_seconds": wall_seconds,
              "returncode": process.returncode, "accepted_increments": len(accepted),
              "final_step_time_s": final_time,
              "job_finished": "Job finished" in output and "*ERROR" not in output}
    (work / "execution.json").write_text(json.dumps(record, indent=2) + "\n")
    if not (record["job_finished"] and process.returncode == 0 and
            len(accepted) == increments and final_time == duration):
        raise RuntimeError(f"The solver did not complete the prescribed loading; see {work / 'stdout.log'}")
    if states and not (work / "accepted_states.bin").is_file():
        raise RuntimeError("Accepted states are missing. Link a solver with --instrumentation accepted_states.")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--case", choices=CASES, default="coarse")
    parser.add_argument("--work", required=True, type=Path, help="New output directory.")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--accepted-states", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_case(args.solver, args.case, args.work, args.timeout,
                              states=args.accepted_states), indent=2))


if __name__ == "__main__":
    main()
