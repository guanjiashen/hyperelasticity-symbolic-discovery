"""Recompute the initial, full-refit, and retained errors reported in SI Table S3."""
import csv
import json

import numpy as np
import sympy as sp

from collect_data_to_energy_deletions import I1, I2, stress_matrix
from fig_data_to_energy import prepare
from paths import FIGURE2, OUTPUT


MEASUREMENTS = {
    "mooney_rivlin": "mooney_rivlin_stress_rows.csv",
    "arruda_boyce": "arruda_boyce_stress_rows.csv",
    "treloar": "fig3_treloar_predictions.csv",
    "meunier": "experiment_predictions.csv",
    "yohsuke": "fig3_yohsuke_predictions.csv",
    "brain": "fig3_brain_predictions.csv",
}


def compare(case):
    with (FIGURE2 / MEASUREMENTS[case["key"]]).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    target = np.asarray([float(row["stress_target"]) for row in rows])
    basis = sorted(case["basis"], key=str)
    matrix = stress_matrix(basis, rows)

    def coefficients(expression):
        by_term = sp.expand(expression).as_coefficients_dict()
        return np.asarray([float(by_term.get(term, 0)) for term in basis])

    def error(values):
        return float(np.sqrt(np.mean((matrix @ values - target) ** 2)))

    full, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    assert rank == len(basis), case["key"]
    return {
        "case": case["key"],
        "unit": case["unit"],
        "scored_rows": len(rows),
        "original_terms": len(basis),
        "retained_terms": len(case["kept"]),
        "reference_rmse": error(coefficients(case["raw"])),
        "full_refit_rmse": error(full),
        "retained_rmse": error(coefficients(case["final_expr"])),
    }


def main():
    results = [compare(case) for case in prepare()]
    archive_path = FIGURE2 / "full_basis_controls.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    for result, reference in zip(results, archive, strict=True):
        for key, value in result.items():
            if key.endswith("_rmse"):
                np.testing.assert_allclose(value, reference[key], rtol=1e-9, atol=1e-12,
                                           err_msg=f"{result['case']} {key}")
            else:
                assert value == reference[key], (result["case"], key)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / archive_path.name).write_text(json.dumps(results, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
    print("Reproduced reference, full-refit, and retained stress RMSEs for all six cases.")


if __name__ == "__main__":
    main()
