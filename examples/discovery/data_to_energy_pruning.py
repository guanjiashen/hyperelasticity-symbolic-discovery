"""Deletion-and-refit diagnostics for the six-case discovery overview.

Every bar is the stress RMSE after deleting the labelled basis and jointly
refitting the remaining coefficients. Removed terms use their accepted
deletion step; retained terms use a further deletion from the final support.
Every value and fixed archived budget is divided by peak input stress.
"""
from functools import lru_cache
import csv
import json

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import figstyle as fs
from collect_data_to_energy_deletions import stress_matrix

from paths import FIGURE2, ROOT

SILICONE_RUN = FIGURE2 / "silicone_pysr/original_seed_42"
SILICONE_SCORE = SILICONE_RUN / "scored.json"
SILICONE_MEASUREMENTS = FIGURE2 / "experiment_predictions.csv"
SOURCE_PATHS = [
    FIGURE2 / "fig2_prune_ledger.json",
    FIGURE2 / "data_to_energy_deletions.json",
    SILICONE_SCORE, SILICONE_MEASUREMENTS,
]
I1, I2 = sp.symbols("I1 I2")


def basis_tex(value):
    basis = sp.sympify(value)
    compact = {I2/I1: r"I_2/I_1", I2**2/I1**2: r"I_2^2/I_1^2",
               I1**2/I2**4: r"I_1^2/I_2^4"}
    return "$" + compact.get(basis, sp.latex(basis).replace("I_{1}", "I_1")
                              .replace("I_{2}", "I_2")) + "$"


def selected_silicone_model():
    record = json.loads(SILICONE_SCORE.read_text(encoding="utf-8"))
    selected, = (row for row in record["candidates"] if row["selected_by_PySR"])
    assert selected["complexity"] == record["selection"]["selected_complexity"]
    return selected


def silicone_trials(selected, case):
    """Independently evaluate both possible deletions from the selected tree."""
    step, = selected["deletion_trace"]
    assert not step["accepted"] and case["basis"] == case["kept"]
    with SILICONE_MEASUREMENTS.open(encoding="utf-8-sig", newline="") as stream:
        measured = list(csv.DictReader(stream))
    target = np.array([float(r["stress_target"]) for r in measured])
    remaining = sorted(case["kept"], key=str)
    assert len(remaining) == 2 and len(measured) == 47
    matrix = stress_matrix(remaining, measured)
    trials = []
    for j, deleted in enumerate(remaining):
        column = matrix[:, [1-j]]
        coeff = np.linalg.lstsq(column, target, rcond=None)[0]
        rmse = float(np.mean((column @ coeff - target)**2)**.5)
        trials.append(dict(basis=str(deleted), retained_basis=[str(remaining[1-j])],
                           value=rmse, removed=False, stage="final_support_deletion"))
    best = min(trials, key=lambda entry: entry["value"])
    np.testing.assert_allclose(best["value"], step["best_trial_rmse47_MPa"])
    assert best["basis"] == step["removed_basis"]
    return sorted(trials, key=lambda t: -t["value"])


def load_pruning_data(cases):
    """Return a JSON-serializable dict keyed by the six case names.

    ``case`` needs ``key`` and ``peak``. All cases use deletion-and-refit
    error. ``value_percent`` and ``budget_percent`` are percent of peak.
    """
    ledger, experiments = (
        json.loads(path.read_text(encoding="utf-8")) for path in SOURCE_PATHS[:2]
    )
    out = {}
    for case in cases:
        key, peak = case["key"], float(case["peak"])
        assert peak > 0
        metric, symbol = "deletion_refit_rmse", r"$100E_P^{(-k)}/P_{\max}$"
        if key in ledger:
            entry = ledger[key]
            rows = [dict(basis=t["basis"], value=t["deletion_rmse"], removed=t["removed"])
                    for t in entry["terms"]]
            rows.sort(key=lambda t: -t["value"])
            budget = entry["limit_rmse"]
            source = SOURCE_PATHS[0]
            scale = "log"
        elif key in experiments["cases"]:
            entry = experiments["cases"][key]
            rows = [dict(basis=t["basis"], value=t["deletion_rmse"],
                         removed=t["removed"], stage=t["stage"])
                    for t in entry["rows"]]
            rows.sort(key=lambda t: -t["value"])
            budget = entry["budget"]
            source = SOURCE_PATHS[1]
            scale = "linear"
        elif key == "meunier":
            silicone = selected_silicone_model()
            rows = silicone_trials(silicone, case)
            budget = silicone["candidate_ceiling_MPa"]
            source = SILICONE_SCORE
            scale = "linear"
        else:
            raise ValueError(f"No frozen pruning record for {key}")
        for row in rows:
            row["value"] = float(row["value"])
            row["value_percent"] = 100 * row["value"] / peak
            assert (row["value"] <= budget) == row["removed"], (key, row)
        assert all(np.isfinite(row["value_percent"]) for row in rows)
        out[key] = dict(metric=metric, xlabel=symbol, rows=rows,
                        budget=float(budget), budget_percent=100 * float(budget) / peak,
                        peak_stress=peak, xscale=scale,
                        source=str(source.relative_to(ROOT)).replace("\\", "/"))
    return out


def draw_pruning(ax, case, data):
    """Draw archived bars on an existing small axis, without prose labels."""
    entry = data[case["key"]] if case["key"] in data else data
    rows = entry["rows"]
    values = np.asarray([r["value_percent"] for r in rows])
    budget = entry["budget_percent"]
    colors = [fs.C_PRUNED if r["removed"] else fs.C_ACCENT for r in rows]
    if entry["xscale"] == "log":
        low = 10 ** (np.floor(np.log10(min(budget, values.min()))) - .35)
        high = 10 ** np.ceil(np.log10(max(budget, values.max())))
        ax.barh(np.arange(len(rows)), values-low, left=low, color=colors,
                height=.56, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        exponents = [int(np.ceil(np.log10(low))), int(np.floor(np.log10(high)))]
        if exponents[1]-exponents[0] >= 4:
            exponents.insert(1, int(round(sum(exponents)/2)))
        ax.set_xticks([10.**e for e in exponents])
        ax.set_xticklabels([rf"$10^{{{e}}}$" for e in exponents])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    else:
        ax.barh(np.arange(len(rows)), values, color=colors, height=.56, zorder=3)
        ax.set_xlim(0, 1.13*max(budget, values.max()))
        ax.xaxis.set_major_locator(MaxNLocator(2, min_n_ticks=2))
    ax.axvline(budget, color="#a04040", ls="--", lw=.65, zorder=4)
    ax.set(yticks=np.arange(len(rows)), yticklabels=[basis_tex(r["basis"]) for r in rows],
           ylim=(len(rows)-.5, -.5))
    # The shared horizontal-axis quantity is defined once in the figure caption.
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelsize=4.8, pad=1, length=1.8, width=.4)
    ax.tick_params(axis="y", labelsize=5.4, pad=1.0, length=0)
    fs.style_axes(ax, grid=False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(.45)
    return entry


@lru_cache(maxsize=12)
def _energy_derivatives(expression):
    energy = sp.sympify(expression)
    return (sp.lambdify((I1, I2), sp.diff(energy, I1), "numpy"),
            sp.lambdify((I1, I2), sp.diff(energy, I2), "numpy"))


def final_stress(case, mode, x):
    """Evaluate the frozen final energy; return physical nominal stress.

    ``x`` is principal stretch in UT/UC/PS/ET and shear amount in SS/SN.
    This performs evaluation only, with no fitting or parameter changes.
    """
    x = np.asarray(x, dtype=float)
    w1, w2 = _energy_derivatives(str(case["final"]))
    if mode in ("SS", "SN"):
        inv = 3 + x*x
        return 2*x*(w1(inv, inv)+w2(inv, inv))
    l2 = x**-.5 if mode in ("UT", "UC") else np.ones_like(x) if mode == "PS" else x
    l3 = 1/(x*l2)
    i1 = x*x+l2*l2+l3*l3
    i2 = (x*l2)**2+(l2*l3)**2+(l3*x)**2
    return 2*(x-x**-3*l2**-2)*(w1(i1,i2)+l2*l2*w2(i1,i2))
