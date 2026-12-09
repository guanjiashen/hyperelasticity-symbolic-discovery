"""Recompute the local Newton error and residual history on the coarse mesh."""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from math import isclose, log2
from pathlib import Path
from struct import unpack

from run import run_case

TIMES = (0.09, 0.135)
EPSILONS = (0.0, 0.001, 0.002, 0.004)
HEIGHT_MM = 82.5


def select_reference(production, refined, time, output):
    baseline = production.read_bytes()
    reference = refined.read_bytes()
    if baseline[:24] != reference[:24] or baseline[:8] != b"DYNST01\0":
        raise ValueError("The two traces use different accepted-state formats.")
    nodes, fields = unpack("<QQ", baseline[8:24])
    width = 8 * (2 + 3 * nodes * fields)
    index = round(time / 0.0009) - 1
    start = 24 + index * width
    end = start + width
    if end > min(len(baseline), len(reference)) or baseline[:start] != reference[:start]:
        raise ValueError("The refined solve did not preserve the prior accepted history.")
    if not isclose(unpack("<d", reference[start:start + 8])[0], time, abs_tol=1e-12):
        raise ValueError("The selected state has the wrong physical time.")
    output.write_bytes(reference[:24] + reference[start:end])


def trace_at(work, time):
    with (work / "newton_trace.csv").open(newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if isclose(float(row["step_time"]), time, abs_tol=1e-8)]


def run_probe(solver, work, time, epsilon, updates, timeout, reference=None):
    options = {"CCX_NEWTON_TRACE": "newton_trace.csv", "CCX_LOCAL_PROBE_TIME": str(time),
               "CCX_LOCAL_PROBE_AMP": str(epsilon), "CCX_LOCAL_MIN_UPDATES": str(updates)}
    if reference:
        options["CCX_MAPPING_REFERENCE"] = str(reference.resolve())
    run_case(solver, "coarse", work, timeout, states=reference is None, diagnostics=options)
    return trace_at(work, time)


def run_checks(solver, work, times, timeout, workers):
    work.mkdir(parents=True, exist_ok=False)
    baseline = work / "unperturbed"
    run_case(solver, "coarse", baseline, timeout, states=True,
             diagnostics={"CCX_NEWTON_TRACE": "newton_trace.csv"})
    output = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for time in times:
            refined = work / f"refined_{time}"
            run_probe(solver, refined, time, 0.2, 8, timeout)
            reference = work / f"reference_{time}.bin"
            select_reference(baseline / "accepted_states.bin", refined / "accepted_states.bin",
                             time, reference)
            results = [pool.submit(run_probe, solver, work / f"map_{time}_{epsilon}",
                                   time, epsilon, 6, timeout, reference)
                       for epsilon in EPSILONS]
            residual_rows = trace_at(baseline, time)
            initial = next(row for row in residual_rows if row["phase"] == "pre_solve")
            residuals = [float(initial["l2"])] + [float(row["l2"]) for row in residual_rows
                                                 if row["phase"] == "post_update"]
            errors = []
            for epsilon, result in zip(EPSILONS, results):
                first_update = next(row for row in result.result() if row["phase"] == "post_update")
                errors.append({"epsilon_mm": epsilon,
                               "first_update_error_mm": float(first_update["reference_displacement_error_l2"])})
            for left, right in zip(errors[1:-1], errors[2:]):
                left["p_epsilon_to_next"] = log2(right["first_update_error_mm"] / left["first_update_error_mm"])
            output.append({"time_s": time, "production_residuals_N": residuals, "scales": errors})
    result = {"reference_length_mm": HEIGHT_MM, "times": output}
    (work / "newton_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path,
                        help="Executable linked with --instrumentation newton_mapping.")
    parser.add_argument("--work", required=True, type=Path, help="New output directory.")
    parser.add_argument("--time", nargs="+", type=float, choices=TIMES, default=TIMES)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        print(json.dumps(run_checks(args.solver, args.work, args.time, args.timeout,
                                   args.workers), indent=2))
    except StopIteration as exc:
        parser.error(f"Expected Newton trace rows were missing in {args.work}: {exc}")


if __name__ == "__main__":
    main()
