"""Refit and prune the 265 new Figure 3 search results and the 25 tolerance checks."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from typing import Any

import numpy as np
import sympy as sp

from paths import FIGURE3, ROOT

MODES = ("UT", "PS", "ET")
I1, I2 = sp.symbols("I1 I2")



def kinematics(mode: str, stretch: Any) -> dict[str, np.ndarray]:
    """Principal stretches, invariants and nominal-stress chain-rule factors."""
    lam = np.asarray(stretch, dtype=np.float64)
    if np.any(lam <= 0):
        raise ValueError("Stretches must be positive")
    mode = mode.upper()
    if mode == "UT":
        lam2 = lam ** -.5
    elif mode == "PS":
        lam2 = np.ones_like(lam)
    elif mode == "ET":
        lam2 = lam
    else:
        raise ValueError(f"Unsupported path {mode!r}")
    lam3 = 1 / (lam * lam2)
    return {
        "stretch": lam, "lambda2": lam2, "lambda3": lam3,
        "I1": lam ** 2 + lam2 ** 2 + lam3 ** 2,
        "I2": (lam * lam2) ** 2 + (lam2 * lam3) ** 2 + (lam3 * lam) ** 2,
        "stress_factor": 2 * (lam - lam ** -3 * lam2 ** -2),
        "dwd_i2_factor": lam2 ** 2,
    }


def parse_expression(expression: str | sp.Expr) -> sp.Expr:
    """Parse invariant expressions; x/y aliases denote shifted invariants."""
    local = {"I1": I1, "I2": I2, "x0": I1, "x1": I2,
             "x_0": I1, "x_1": I2, "x": I1 - 3, "y": I2 - 3,
             "square": lambda a: a ** 2}
    if isinstance(expression, sp.Expr):
        expression = str(expression)
    result = sp.sympify(str(expression).replace("^", "**"), locals=local,
                        rational=True)
    if result.free_symbols - {I1, I2}:
        raise ValueError(f"Unknown expression symbols: {result.free_symbols}")
    return sp.cancel(result)


def _array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    return np.broadcast_to(np.asarray(value, dtype=float), shape).copy()


def evaluate_expression(expression: str | sp.Expr, mode: str,
                        stretch: Any) -> np.ndarray:
    energy = parse_expression(expression)
    f1 = sp.lambdify((I1, I2), sp.diff(energy, I1), "numpy")
    f2 = sp.lambdify((I1, I2), sp.diff(energy, I2), "numpy")
    k = kinematics(mode, stretch)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        w1 = _array(f1(k["I1"], k["I2"]), k["stretch"].shape)
        w2 = _array(f2(k["I1"], k["I2"]), k["stretch"].shape)
        return k["stress_factor"] * (w1 + k["dwd_i2_factor"] * w2)


def _lstsq(matrix: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    norms = np.linalg.norm(matrix, axis=0)
    scales = np.where(norms > 0., norms, 1.)
    scaled = matrix / scales
    coefficient, _, rank, singular = np.linalg.lstsq(scaled, target, rcond=None)
    return coefficient / scales, int(rank), singular


def refit_and_prune_expression(expression: str | sp.Expr,
                               measured_mode_data: dict[str, dict],
                               rmse_tolerance: float = .02) -> dict:
    """Refit/prune only terms present in the discovered expression.

    The selected PySR expression's original coefficients determine the
    fixed budget (1+tau)*raw_RMSE. The full-support refit is diagnostic.
    Every trial deletion refits all survivors, and the final survivors are
    jointly refitted again. No model name or true coefficients are accepted.
    """
    if rmse_tolerance < 0:
        raise ValueError("Pruning tolerance must be nonnegative")
    expanded = sp.expand(parse_expression(expression))
    terms, initial_coefficients = [], []
    for term in sp.Add.make_args(expanded):
        coefficient, basis = term.as_coeff_Mul()
        if not basis.free_symbols:
            continue
        if not coefficient.is_number:
            raise ValueError(f"Nonlinear symbolic coefficient in {term}")
        value = float(coefficient)
        if not np.isfinite(value):
            raise ValueError("Nonfinite discovered coefficient")
        terms.append(basis)
        initial_coefficients.append(value)
    targets, blocks = [], []
    for mode, row in measured_mode_data.items():
        stretch = np.asarray(row["stretch"], dtype=float)
        target = np.asarray(row["stress"], dtype=float)
        if target.shape != stretch.shape or not np.all(np.isfinite(target)):
            raise ValueError(f"Invalid measured stress on {mode}")
        targets.append(target)
        if terms:
            block = np.column_stack([evaluate_expression(term, mode, stretch) for term in terms])
            if not np.all(np.isfinite(block)):
                raise ValueError(f"Nonfinite discovered-term stresses on {mode}")
            blocks.append(block)
    target = np.concatenate(targets)
    if not terms:
        rmse = float(np.sqrt(np.mean(target ** 2)))
        return {"raw_expression": str(expression), "refitted_expression": "0",
                "final_expression": "0", "terms": [], "removed_terms": [],
                "raw_rmse_MPa": rmse, "full_refit_rmse_MPa": rmse,
                "final_rmse_MPa": rmse, "rmse_tolerance": rmse_tolerance,
                "rmse_floor_MPa": 0.0, "rmse_limit_MPa": (1 + rmse_tolerance) * rmse,
                "trace": [], "no_true_terms_supplied": True}
    matrix = np.vstack(blocks)
    initial = np.array(initial_coefficients)
    active = list(range(len(terms)))

    def fitted(indices: list[int]) -> tuple[np.ndarray, float]:
        coefficient, _, _ = _lstsq(matrix[:, indices], target)
        residual = matrix[:, indices] @ coefficient - target
        return coefficient, float(np.sqrt(np.mean(residual ** 2)))

    def text(indices: list[int], coefficient: np.ndarray) -> str:
        energy = sp.Integer(0)
        for i, value in zip(indices, coefficient):
            reference = terms[i].subs({I1: 3, I2: 3})
            if not reference.is_finite:
                raise ValueError(f"Discovered basis is singular at the reference state: {terms[i]}")
            energy += sp.Float(float(value), 17) * (terms[i] - reference)
        return str(sp.expand(energy))

    raw_rmse = float(np.sqrt(np.mean((matrix @ initial - target) ** 2)))
    full_coefficient, e0 = fitted(active)
    full_expression = text(active, full_coefficient)
    limit = (1 + rmse_tolerance) * raw_rmse
    trace = [{"stage": "joint_full_refit", "active_indices": active.copy(),
              "term_count": len(active), "stress_rmse_MPa": e0,
              "expression": full_expression, "accepted": True}]
    removed_terms = []
    while len(active) > 1:
        candidates = []
        for removed in active:
            surviving = [i for i in active if i != removed]
            coefficients, error = fitted(surviving)
            candidates.append({"removed_index": removed, "removed_basis": str(terms[removed]),
                               "active_indices": surviving, "coefficients": coefficients,
                               "stress_rmse_MPa": error})
        best = min(candidates, key=lambda c: (c["stress_rmse_MPa"], c["removed_index"]))
        accepted = best["stress_rmse_MPa"] <= limit
        trial_records = [{key: value for key, value in c.items() if key != "coefficients"}
                         for c in candidates]
        trace.append({"stage": "deletion_and_joint_refit", "term_count": len(active) - 1,
                      "removed_basis": best["removed_basis"],
                      "stress_rmse_MPa": best["stress_rmse_MPa"],
                      "expression": text(best["active_indices"], best["coefficients"]),
                      "accepted": accepted, "trials": trial_records})
        if not accepted:
            break
        removed_terms.append(best["removed_basis"])
        active = best["active_indices"]
    final_coefficients, final_error = fitted(active)
    return {
        "raw_expression": str(expression), "refitted_expression": full_expression,
        "final_expression": text(active, final_coefficients),
        "terms": [str(t) for t in terms], "active_indices": active,
        "initial_coefficients": initial.tolist(), "full_refit_coefficients": full_coefficient.tolist(),
        "final_coefficients": final_coefficients.tolist(), "removed_terms": removed_terms,
        "raw_rmse_MPa": raw_rmse, "full_refit_rmse_MPa": e0,
        "final_rmse_MPa": final_error, "rmse_tolerance": rmse_tolerance,
        "rmse_floor_MPa": 0.0, "rmse_limit_MPa": limit, "trace": trace,
        "no_true_terms_supplied": True,
    }

def load_json(name):
    with gzip.open(FIGURE3 / name, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_measured():
    measured = {}
    with gzip.open(FIGURE3 / "noise_stress_samples.csv.gz", "rt",
                   encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            run = measured.setdefault(row["run_id"], {})
            mode = run.setdefault(row["mode"], {"stress": [], "stretch": []})
            mode["stress"].append(float(row["nominal_stress_mpa"]))
            mode["stretch"].append(float(row["stretch"]))
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--searches", default=ROOT / "data/reproduction/searches.json.gz")
    args = parser.parse_args()
    original = {row["run_id"]: row for row in load_json("summary.json.gz")["runs"]}
    reanalysis = {row["run_id"]: row for row in load_json("noise_tau06.json.gz")["runs"]}
    measured = load_measured()
    assert measured.keys() == reanalysis.keys()
    clean = load_json("clean_stress_samples.json.gz")
    with gzip.open(args.searches, "rt") as stream:
        reruns = json.load(stream)["mr"]
    assert len(clean) == 49 and original.keys() == reruns.keys()
    counts = {tau: {} for tau in (.02, .06)}
    recovered = {tau: dict.fromkeys((0., .005, .01, .02, .05), 0) for tau in counts}
    grid_checked = 0
    for identifier, run in original.items():
        raw = reruns[identifier]["selection"]["raw_expression"]
        assert raw == run["raw_expression"]
        sigma = run["noise_fraction"]
        dataset = measured[identifier] if sigma else clean[run["case_id"]]
        if identifier in measured:
            assert raw == reanalysis[identifier]["raw_expression"]
            assert dataset == measured[identifier]
        for tau, archived in ((.02, original), (.06, reanalysis)):
            if identifier not in archived:
                continue
            result = refit_and_prune_expression(raw, dataset, rmse_tolerance=tau)
            reference = archived[identifier]["pruning"]
            keys = ["raw_rmse_MPa", "full_refit_rmse_MPa", "final_rmse_MPa", "rmse_limit_MPa"]
            np.testing.assert_allclose([result[key] for key in keys],
                                       [reference[key] for key in keys],
                                       rtol=1e-10, atol=1e-12, err_msg=identifier)
            active = result["active_indices"]
            surviving = [result["terms"][i] for i in active]
            assert surviving == [reference["terms"][i] for i in reference["active_indices"]]
            coefficients = sp.expand(parse_expression(reference["final_expression"])).as_coefficients_dict()
            np.testing.assert_allclose(result["final_coefficients"],
                                       [float(coefficients[parse_expression(term)]) for term in surviving],
                                       rtol=1e-9, atol=1e-12)
            if tau == .02:
                grid_checked += 1
            if identifier not in measured:
                continue
            counts[tau][sigma] = counts[tau].get(sigma, 0) + 1
            recovered[tau][sigma] += set(surviving) == {"I1", "I2"}
    assert grid_checked == 265
    print("Reproduced the 265 full-grid refits and pruning decisions.")
    assert all(counts[tau] == {level: 5 for level in (0., .005, .01, .02, .05)}
               for tau in counts)
    for tau, cohorts in recovered.items():
        archive = original if tau == .02 else reanalysis
        for sigma, successes in cohorts.items():
            matching = [archive[identifier] for identifier in measured
                        if archive[identifier]["noise_fraction"] == sigma]
            assert successes == sum(run["strict_structure_success"] for run in matching)
        print(f"tau={tau:g}: support recoveries {cohorts}")
    print("Reproduced both pruning tolerances for all 25 baseline runs.")


if __name__ == "__main__":
    main()
