"""Reproduce experimental deletion/refit diagnostics for manuscript Fig. 2.

The archived pruning decisions, fixed budgets, and final laws are preserved.
Removed terms are evaluated at their accepted deletion step; surviving terms
are evaluated as a further deletion from the final support. All least-squares
trials use the archived measured stresses and saved invariant coordinates.

Run: python examples/discovery/collect_data_to_energy_deletions.py
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import sympy as sp

from paths import FIGURE2 as DATA, OUTPUT as OUT, ROOT
TRACE = DATA / "fig3_experiments.json"
OUTPUT = OUT / "data_to_energy_deletions.json"
I1, I2 = sp.symbols("I1 I2")
CASES = {"treloar": "MPa", "yohsuke": "kPa", "brain": "kPa"}


def stress_matrix(bases, rows):
    """Match the original pipeline's saved invariants and stress factors."""
    x = np.asarray([float(row["stretch"]) for row in rows])
    i1 = np.asarray([float(row["I1"]) for row in rows])
    i2 = np.asarray([float(row["I2"]) for row in rows])
    modes = np.asarray([row["mode"] for row in rows])
    factor, second_factor = np.empty_like(x), np.empty_like(x)
    for mode in set(modes):
        mask = modes == mode
        coordinate = x[mask]
        if mode in ("UT", "UC"):
            factor[mask] = 2 * (coordinate - coordinate**-2)
            second_factor[mask] = 1 / coordinate
        elif mode == "PS":
            factor[mask] = 2 * (coordinate - coordinate**-3)
            second_factor[mask] = 1
        elif mode == "ET":
            factor[mask] = 2 * (coordinate - coordinate**-5)
            second_factor[mask] = coordinate**2
        elif mode in ("SS", "SN"):
            factor[mask] = 2 * coordinate
            second_factor[mask] = 1
        else:
            raise ValueError(f"Unsupported loading mode: {mode}")
    columns = []
    for basis in bases:
        d1 = sp.lambdify((I1, I2), sp.diff(basis, I1), "numpy")
        d2 = sp.lambdify((I1, I2), sp.diff(basis, I2), "numpy")
        columns.append(factor * (d1(i1, i2) + second_factor * d2(i1, i2)))
    return np.column_stack(columns)


def collect_case(key, unit, trace):
    csv_path = DATA / f"fig3_{key}_predictions.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        samples = list(csv.DictReader(stream))
    target = np.asarray([float(row["stress_target"]) for row in samples])
    terms = [term for term in sp.Add.make_args(sp.expand(sp.sympify(trace["raw_expression"])))
             if term.has(I1, I2)]
    coefficients = np.asarray([float(term.as_coeff_Mul()[0]) for term in terms])
    bases = [term.as_coeff_Mul()[1] for term in terms]
    names = [str(basis) for basis in bases]
    matrix = stress_matrix(bases, samples)
    scale = float(np.sqrt(np.mean(target**2)))
    all_indices = list(range(len(bases)))

    def rmse(prediction):
        return float(np.sqrt(np.mean((prediction - target)**2)))

    def fit(active):
        selected = matrix[:, active]
        fitted, _, rank, _ = np.linalg.lstsq(selected / scale, target / scale, rcond=None)
        assert rank == len(active), (key, active, rank)
        return rmse(selected @ fitted), fitted

    baseline = rmse(matrix @ coefficients)
    np.testing.assert_allclose(baseline, trace["pareto"][0]["stress_rmse"], rtol=0, atol=1e-8)
    budget = (1 + float(trace["tolerance"])) * baseline
    full_refit_rmse, full_refit_coefficients = fit(all_indices)
    active = all_indices.copy()
    diagnostics = {}
    replay = []

    def trial(removed_index, current, stage, removed):
        retained = [index for index in current if index != removed_index]
        error, fitted = fit(retained)
        return dict(
            basis=names[removed_index], deletion_rmse=error, removed=removed,
            active_basis=[names[index] for index in current],
            retained_basis=[names[index] for index in retained],
            refitted_coefficients={names[index]: float(value)
                                   for index, value in zip(retained, fitted)},
            stage=stage,
        )

    for step, archived in enumerate(trace["pareto"][1:], start=1):
        removed_basis = sp.sympify(archived["removed_term"]).as_coeff_Mul()[1]
        removed_index = bases.index(removed_basis)
        assert removed_index in active
        row = trial(removed_index, active, f"accepted_deletion_step_{step}", True)
        np.testing.assert_allclose(row["deletion_rmse"], archived["stress_rmse"], rtol=0, atol=1e-8)
        assert len(row["retained_basis"]) == archived["term_count"]
        assert bool(row["deletion_rmse"] <= budget) == archived["accepted"]
        replay.append(dict(step=step, basis=str(removed_basis), accepted=archived["accepted"],
                           archived_rmse=archived["stress_rmse"],
                           recomputed_rmse=row["deletion_rmse"]))
        if archived["accepted"]:
            diagnostics[removed_index] = row
            active = [index for index in active if index != removed_index]
        else:
            break

    for index in active:
        row = trial(index, active, "further_deletion_from_final_support", False)
        assert row["deletion_rmse"] > budget, (key, row)
        diagnostics[index] = row
    assert len(diagnostics) == len(bases)
    final_expression = sp.expand(sp.sympify(trace["final_expression"]))
    final_coefficients = final_expression.as_coefficients_dict()
    final_basis = {basis for basis in final_coefficients if basis.has(I1, I2)}
    assert final_basis == {bases[index] for index in active}
    final_values = np.asarray([float(final_coefficients.get(basis, 0)) for basis in bases])
    final_rmse = rmse(matrix @ final_values)
    last_accepted = [entry for entry in trace["pareto"] if entry["accepted"]][-1]
    np.testing.assert_allclose(final_rmse, last_accepted["stress_rmse"], rtol=0, atol=1e-8)
    terminal_refit_rmse, terminal_refit_coefficients = fit(active)
    return dict(
        unit=unit, sample_count=len(samples),
        sample_counts_by_mode=dict(sorted(Counter(row["mode"] for row in samples).items())),
        peak_stress=float(np.max(np.abs(target))),
        metric="deletion_refit_rmse",
        budget=budget, relative_tolerance=float(trace["tolerance"]),
        budget_reference="archived_unpruned_SR_coefficients",
        pre_pruning_rmse=baseline,
        final_rmse=final_rmse,
        full_support_refit_rmse=full_refit_rmse,
        full_support_refitted_coefficients=dict(zip(names, map(float, full_refit_coefficients))),
        final_support_refit_rmse=terminal_refit_rmse,
        final_support_refitted_coefficients={names[index]: float(value)
                                            for index, value in zip(active, terminal_refit_coefficients)},
        rows=[diagnostics[index] for index in all_indices],
        archived_trace_verification=replay,
        source_csv=str(csv_path.relative_to(ROOT)).replace("\\", "/"),
    )


def main():
    traces = json.loads(TRACE.read_text(encoding="utf-8"))
    cases = {key: collect_case(key, unit, traces[key]) for key, unit in CASES.items()}
    sources = [TRACE, *[DATA / f"fig3_{key}_predictions.csv" for key in CASES], Path(__file__).resolve()]
    record = dict(
        description="Reproduced experimental deletion-and-refit diagnostics; archived pruning decisions and final laws unchanged.",
        sources={str(path.relative_to(ROOT)).replace("\\", "/"):
                 hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        method={
            "fit": "Unconstrained pooled ordinary least squares, equal weight per measured stress sample.",
            "coordinates": "Saved CSV invariants reproduce the original float32 preprocessing; stress factors use saved stretches in float64.",
            "normalization": "The complete design matrix and target are divided by target RMS before numpy.linalg.lstsq(rcond=None); this common factor does not alter the least-squares objective.",
            "removed_rows": "Error at the archived accepted deletion step, with all other currently active coefficients jointly refitted.",
            "retained_rows": "Error on further deletion from the final retained support, with all remaining coefficients jointly refitted.",
            "budget": "Fixed original SR-expression RMSE times (1+tolerance), matching the archived experimental pruning runs. Full-support refit RMSE is diagnostic only.",
            "validation": "All archived accepted/rejected candidate RMSEs and final-law RMSEs reproduced within absolute tolerance 1e-8; retained trials exceed the fixed budget.",
        },
        cases=cases,
    )
    OUT.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for key, case in cases.items():
        print(f"{key}: {len(case['rows'])} deletion trials; archived trace verified; budget={case['budget']:.12g} {case['unit']}")
    print("Saved", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
