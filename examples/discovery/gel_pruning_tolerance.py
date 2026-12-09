"""Reproduce Polymer-gel pruning at several fixed stress-error tolerances.

Run ``python examples/discovery/gel_pruning_tolerance.py`` from the project root.
Primary tolerances use E <= (1+tau)*E0, where E0 is the error of the
archived original symbolic candidate. Peak-normalized budgets are separately
labelled diagnostics only. No neural training or symbolic search is rerun.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import sympy as sp

from collect_data_to_energy_deletions import stress_matrix

from paths import FIGURE2, HERE, OUTPUT as OUT, ROOT

TRACE_PATH = FIGURE2 / "fig3_experiments.json"
CSV_PATH = FIGURE2 / "fig3_yohsuke_predictions.csv"
OUTPUT = OUT / "gel_pruning_tolerance.json"
I1, I2 = sp.symbols("I1 I2")
PRIMARY_TOLERANCES = (.02, .15, .85)


def exact_coordinates(mode, stretch):
    x = np.asarray(stretch, dtype=float)
    l2 = x**-.5 if mode == "UT" else np.ones_like(x) if mode == "PS" else x
    l3 = 1 / (x*l2)
    return x*x+l2*l2+l3*l3, (x*l2)**2+(l2*l3)**2+(l3*x)**2


def nominal_stress(expression, mode, stretch, invariants=None):
    """Evaluate derivatives directly, independently of the regression matrix."""
    x = np.asarray(stretch, dtype=float)
    i1, i2 = exact_coordinates(mode, x) if invariants is None else invariants
    w1 = sp.lambdify((I1, I2), sp.diff(expression, I1), "numpy")
    w2 = sp.lambdify((I1, I2), sp.diff(expression, I2), "numpy")
    factor = {"UT": 2*(x-x**-2), "PS": 2*(x-x**-3), "ET": 2*(x-x**-5)}[mode]
    second = {"UT": 1/x, "PS": np.ones_like(x), "ET": x*x}[mode]
    return np.asarray(factor*(w1(i1, i2)+second*w2(i1, i2)))


def analyze():
    trace = json.loads(TRACE_PATH.read_text(encoding="utf-8"))["yohsuke"]
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    target = np.asarray([float(row["stress_target"]) for row in rows])
    modes = np.asarray([row["mode"] for row in rows])
    x = np.asarray([float(row["stretch"]) for row in rows])
    saved_i1 = np.asarray([float(row["I1"]) for row in rows])
    saved_i2 = np.asarray([float(row["I2"]) for row in rows])
    raw = sp.expand(sp.sympify(trace["raw_expression"]))
    terms = [term for term in sp.Add.make_args(raw) if term.has(I1, I2)]
    bases = [term.as_coeff_Mul()[1] for term in terms]
    names = list(map(str, bases))
    raw_coefficients = np.asarray([float(term.as_coeff_Mul()[0]) for term in terms])
    matrix = stress_matrix(bases, rows)
    scale = float(np.sqrt(np.mean(target**2)))
    peak = float(np.max(np.abs(target)))
    full = list(range(len(bases)))

    def rmse(prediction):
        return float(np.sqrt(np.mean((prediction-target)**2)))

    baseline_rmse = rmse(matrix @ raw_coefficients)
    np.testing.assert_allclose(baseline_rmse, trace["pareto"][0]["stress_rmse"], atol=1e-12, rtol=0)

    def fit(active):
        selected = matrix[:, active]
        coeff, _, rank, _ = np.linalg.lstsq(selected/scale, target/scale, rcond=None)
        assert rank == len(active), (active, rank)
        return coeff, rmse(selected @ coeff)

    def expression_for(active, coeff):
        # Round-trip float64 coefficients; the reference constant affects no stress.
        expression = sum(sp.Float(repr(float(c)), 17)*bases[i] for i, c in zip(active, coeff))
        return sp.expand(expression-expression.subs({I1: 3, I2: 3})) if active else sp.Integer(0)

    def model(active, coeff):
        expression = expression_for(active, coeff)
        prediction = matrix[:, active] @ coeff
        error = rmse(prediction)
        curves, point_predictions = {}, {}
        for mode in ("UT", "PS", "ET"):
            mask = modes == mode
            xx = x[mask]
            direct = nominal_stress(expression, mode, xx, (saved_i1[mask], saved_i2[mask]))
            np.testing.assert_allclose(direct, prediction[mask], atol=1e-12, rtol=1e-12)
            grid = np.linspace(1., float(xx.max()), 241)
            curves[mode] = dict(stretch=grid.tolist(), stress=nominal_stress(expression, mode, grid).tolist())
            point_predictions[mode] = dict(
                stretch=xx.tolist(), stress_target=target[mask].tolist(),
                stress_prediction=prediction[mask].tolist(),
                stress_prediction_exact_coordinates=nominal_stress(expression, mode, xx).tolist(),
                rmse=rmse_mode(prediction[mask], target[mask]),
            )
        # A finite-difference check uses independent invariant coordinates and
        # catches differentiation mistakes without relying on the fitting matrix.
        f = sp.lambdify((I1, I2), expression, "numpy")
        u = np.array([3.2, 4.7, 8.3, 14.2])
        v = np.array([3.3, 5.1, 7.9, 17.4])
        for variable, coordinate in ((I1, u), (I2, v)):
            h = 1e-5*coordinate
            if variable == I1:
                numerical = (f(u+h, v)-f(u-h, v))/(2*h)
            else:
                numerical = (f(u, v+h)-f(u, v-h))/(2*h)
            analytic = sp.lambdify((I1, I2), sp.diff(expression, variable), "numpy")(u, v)
            np.testing.assert_allclose(numerical, analytic, rtol=1e-7, atol=1e-9)
        assert abs(float(expression.subs({I1: 3, I2: 3}))) < 1e-13
        return dict(expression=str(expression), term_count=len(active),
                    active_basis=[names[i] for i in active],
                    coefficients={names[i]: float(c) for i, c in zip(active, coeff)},
                    rmse=error, rmse_percent_peak=100*error/peak,
                    relative_change_percent=100*(error/baseline_rmse-1),
                    curves=curves, point_predictions=point_predictions)

    def trials(active):
        result = []
        for removed in active:
            retained = [i for i in active if i != removed]
            coeff, error = fit(retained)
            result.append(dict(removed_basis=names[removed], removed_index=removed,
                               retained_indices=retained,
                               retained_basis=[names[i] for i in retained],
                               refitted_coefficients={names[i]: float(c) for i, c in zip(retained, coeff)},
                               expression=str(expression_for(retained, coeff)),
                               rmse=error, rmse_percent_peak=100*error/peak,
                               critical_relative_tolerance=error/baseline_rmse-1))
        return result

    def run(tolerance, budget_mode="relative_baseline_increase"):
        budget = ((1+tolerance)*baseline_rmse if budget_mode == "relative_baseline_increase"
                  else tolerance*peak)
        active = full.copy()
        coeff = raw_coefficients.copy()
        steps, removed_rows = [], []
        while active:
            candidates = trials(active)
            best = min(candidates, key=lambda trial: trial["rmse"])
            accepted = best["rmse"] <= budget
            for candidate in candidates:
                candidate["admissible"] = candidate["rmse"] <= budget
                candidate["selected"] = candidate is best
            steps.append(dict(step=len(steps)+1, active_basis=[names[i] for i in active],
                              term_count_before=len(active), trials=candidates,
                              selected_removed_basis=best["removed_basis"],
                              selected_rmse=best["rmse"], accepted=accepted))
            if not accepted:
                break
            removed_rows.append(dict(basis=best["removed_basis"], removed=True,
                                     deletion_rmse=best["rmse"], value_percent=best["rmse_percent_peak"],
                                     stage=f"accepted_deletion_step_{len(steps)}"))
            active = best["retained_indices"]
            coeff = np.array([best["refitted_coefficients"][names[i]] for i in active])
        final = model(active, coeff)
        final_rows = [dict(basis=trial["removed_basis"], removed=False,
                           deletion_rmse=trial["rmse"], value_percent=trial["rmse_percent_peak"],
                           stage="further_deletion_from_final_support") for trial in trials(active)]
        diagnostic_rows = sorted(removed_rows+final_rows, key=lambda row: names.index(row["basis"]))
        assert all((row["deletion_rmse"] <= budget) == row["removed"] for row in diagnostic_rows)
        return dict(tolerance=tolerance, tolerance_percent=100*tolerance,
                    budget_mode=budget_mode, budget=budget, budget_percent_peak=100*budget/peak,
                    steps=steps, diagnostic_rows=diagnostic_rows, final=final)

    runs = [run(tolerance) for tolerance in PRIMARY_TOLERANCES]
    assert [entry["final"]["term_count"] for entry in runs] == [4, 3, 2]
    archived_final = sp.expand(sp.sympify(trace["final_expression"]))
    fitted_final = sp.sympify(runs[0]["final"]["expression"])
    for invariant in (I1, I2):
        delta = sp.diff(fitted_final-archived_final, invariant)
        # Archived printed coefficients carry 12 significant digits.
        assert max(abs(float(c)) for c in sp.Poly(delta*I1**2, I1, I2).coeffs()) < 1e-11
    for step, archived in zip(runs[0]["steps"], trace["pareto"][1:]):
        np.testing.assert_allclose(step["selected_rmse"], archived["stress_rmse"], rtol=0, atol=1e-12)
        assert step["accepted"] == archived["accepted"]
        assert sp.sympify(step["selected_removed_basis"]) == sp.sympify(archived["removed_term"]).as_coeff_Mul()[1]

    # Complete greedy path is a diagnostic; an actual run stops at its budget.
    active, path = full.copy(), []
    while active:
        candidates = trials(active)
        best = min(candidates, key=lambda trial: trial["rmse"])
        path.append(dict(term_count_before=len(active), trials=candidates,
                         best_removed_basis=best["removed_basis"], best_rmse=best["rmse"],
                         best_rmse_percent_peak=best["rmse_percent_peak"],
                         critical_relative_tolerance=best["critical_relative_tolerance"]))
        active = best["retained_indices"]
    full_coefficients, _ = fit(full)
    source_paths = [TRACE_PATH, CSV_PATH, Path(__file__).resolve(),
                    HERE / "collect_data_to_energy_deletions.py"]
    record = dict(
        case="yohsuke", material="Polymer gel", stress_unit="kPa", energy_unit="kPa",
        sample_count=len(rows), sample_counts_by_mode=dict(Counter(modes)), peak_stress=peak,
        basis=names, baseline=dict(raw=model(full, raw_coefficients),
                                  full_refit=model(full, full_coefficients),
                                  archived_raw_expression=trace["raw_expression"]),
        runs=runs,
        diagnostics=dict(relative_06=run(.06),
                         peak_fraction_runs=[run(tolerance, "fraction_of_peak_stress") for tolerance in (.02, .06)]),
        greedy_path=path,
        method=dict(
            fit="Unconstrained pooled ordinary least squares; equal weight per measured stress sample.",
            pruning="Try deleting every active basis, jointly refit all remaining coefficients, accept the lowest-RMSE trial if within the fixed budget; otherwise stop.",
            primary_budget="E <= (1+tau)*E0. E0 is the archived original symbolic-candidate RMSE, not the full-support refit RMSE.",
            diagnostic_peak_budget="E <= tau*Pmax, a distinct convention included only under diagnostics.peak_fraction_runs.",
            normalization="Both matrix and target divided by target RMS before numpy.linalg.lstsq(rcond=None).",
            coordinates="Fits use archived CSV invariants to reproduce float32 preprocessing. Smooth curves use exact float64 path invariants.",
            units="The archived gel stress values are kPa, despite stress_mpa naming in some upstream tables.",
            reference_shift="Every emitted expression is shifted to Psi(3,3)=0; constants do not enter stress fitting.",
        ),
        validation=dict(archived_02_trace_reproduced=True,
                        direct_derivative_stress_agrees_with_matrix=True,
                        finite_difference_energy_derivatives_checked=True,
                        reference_energy_zero=True),
        source_sha256={str(path.relative_to(ROOT)).replace("\\", "/"):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
    )
    return record


def rmse_mode(prediction, target):
    return float(np.sqrt(np.mean((prediction-target)**2)))


def main():
    record = analyze()
    OUT.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print(f"Original RMSE: {record['baseline']['raw']['rmse']:.12g} kPa")
    for run in record["runs"]:
        final = run["final"]
        print(f"tau={100*run['tolerance']:g}%: {final['term_count']} terms; RMSE={final['rmse']:.12g} kPa; {final['rmse_percent_peak']:.6g}% of peak")
        print(final["expression"])
    print("Saved", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
