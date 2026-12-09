"""Verify the frozen Figure 7 sources and optionally recreate its three panels."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import mpmath as mp
import numpy as np


HERE = Path(__file__).resolve().parent
MODELS = ("SR", "NN8")
DEPTHS = (1, 2, 4, 8)
WIDTHS = (8, 16, 32, 64)


def load_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def load_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_hashes():
    manifest = load_json("provenance.json")
    for name, record in manifest.items():
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if actual != record["release_sha256"]:
            raise ValueError(f"Hash mismatch for {name}")


def histories():
    models = {row["model"]: row for row in load_json("fe/summary.json")["models"]}
    iterations = load_csv("fe/iteration_history.csv")
    histories = {}
    for model in MODELS:
        data = np.genfromtxt(HERE / f"fe/{model.lower()}_history.csv", delimiter=",", names=True)
        histories[model] = data
        summary = models[model]
        assert np.all(np.diff(data["time_s"]) > 0)
        assert len(data) == summary["accepted_increments"] + 1
        np.testing.assert_allclose(
            [data["time_s"][-1], data["grip_displacement_mm"][-1],
             data["total_top_constraint_force_N"][-1]],
            [summary["last_accepted_time_s"], summary["final_grip_displacement_mm"],
             summary["final_force_N"]],
            rtol=0, atol=1e-10,
        )
        rows = [row for row in iterations if row["model"] == model]
        assert sum(int(row["accepted"]) for row in rows) == summary["accepted_increments"]
        assert sum(int(row["Newton_updates"]) for row in rows) == summary["Newton_updates_all_attempts"]
        assert bool(int(rows[-1]["accepted"])) == summary["completed"]
    assert models["SR"]["completed"] and models["SR"]["accepted_increments"] == 200
    assert not models["NN8"]["completed"] and models["NN8"]["accepted_increments"] == 127
    return histories, models


def workload_timing():
    trials = defaultdict(list)
    for row in load_csv("timing/evaluation_trials.csv"):
        if row["phase"] == "evaluations" and row["model"] in MODELS:
            trials[row["model"], int(row["evaluations"])].append(float(row["cpu_seconds"]))
    timing = {model: [] for model in MODELS}
    for archived in load_json("timing/evaluation_summary.json")["evaluation_curve"]:
        model = archived["model"]
        if model not in MODELS:
            continue
        count = archived["evaluations_per_trial"]
        series = trials[model, count]
        assert len(series) == archived["trials"] == 5
        moments = (median(series), min(series), max(series))
        np.testing.assert_allclose(moments, [archived[f"cpu_seconds_{key}"]
                                             for key in ("median", "min", "max")], rtol=1e-13, atol=0)
        timing[model].append((count, *moments))
    assert len(timing["SR"]) == len(timing["NN8"]) == 6
    return {model: np.array(sorted(rows)) for model, rows in timing.items()}


def architecture_timing():
    trials = defaultdict(list)
    for row in load_csv("timing/architecture_trials.csv"):
        if row["phase"] == "architecture":
            trials[row["model"]].append(float(row["cpu_seconds"]) * 1e9 / int(row["evaluations"]))
    costs = defaultdict(list)
    reference = None
    for archived in load_json("timing/architecture_summary.json")["architecture_costs"]:
        series = trials[archived["name"]]
        assert len(series) == archived["trials"] == 5
        cost = median(series)
        np.testing.assert_allclose(cost, archived["cpu_ns_per_evaluation_median"], rtol=1e-13, atol=0)
        if archived["name"] == "SR":
            reference = cost
        elif archived["kind"] == "controlled_untrained":
            costs[archived["hidden_depth"], archived["width"]].append((archived["seed"], cost))
    assert reference is not None
    assert set(costs) == {(depth, width) for depth in DEPTHS for width in WIDTHS}
    medians = np.empty((len(DEPTHS), len(WIDTHS)))
    for i, depth in enumerate(DEPTHS):
        for j, width in enumerate(WIDTHS):
            seeds = costs[depth, width]
            assert len(seeds) == 3 and {seed for seed, _ in seeds} == {1729, 2718, 3141}
            medians[i, j] = median(cost for _, cost in seeds)
    return medians / reference, reference


def verify_diagnosis():
    accepted = np.genfromtxt(HERE / "diagnostics/accepted_points.csv", delimiter=",", names=True)
    assert len(accepted) == 5924
    negative = accepted[accepted["NN8_sampled_minimum_MPa"] < 0]
    assert set(zip(negative["element"], negative["point"])) == {
        (element, point) for element in (5867, 5868) for point in (1, 2)
    }
    assert np.all(accepted["SR_sampled_minimum_MPa"] > 0)
    tangent = load_json("diagnostics/tracked_mode.json")
    assert len(tangent) == 4 and [row["update"] for row in tangent
                                 if row["effective_min_eigenvalue_N_per_mm"] < 0] == [1, 2, 4]

    # Independent energy-only verification along the archived constant-J direction.
    scan = load_json("diagnostics/material_scan.json")
    state = scan["records"][-1]
    witness = state["models"]["NN8"]["isochoric_rank_one_worst_point_direction_check"]
    model = load_json("../neural_timing/NN8.json")
    with mp.workdps(60):
        deformation = mp.matrix(witness["F"])
        outer = mp.matrix(witness["polarization_a"]) * mp.matrix(witness["reference_direction_N"]).T

        def energy(t):
            current = deformation + t * outer
            tensor = current.T * current
            volume = mp.det(current)
            tr = sum(tensor[i, i] for i in range(3))
            second = (tr**2 - sum(value**2 for value in tensor)) / 2
            layer_input = [tr / volume**(mp.mpf(2) / 3), second / volume**(mp.mpf(4) / 3)]
            for i, layer in enumerate(model["layers"]):
                layer_input = [mp.mpf(bias) + sum(mp.mpf(w) * value
                                                 for w, value in zip(weights, layer_input))
                               for weights, bias in zip(layer["weight"], layer["bias"])]
                if i < len(model["layers"]) - 1:
                    layer_input = [value if value > model["threshold"] else mp.log1p(mp.exp(value))
                                   for value in layer_input]
            return layer_input[0] + scan["bulk_modulus_MPa"] * (volume - 1 - mp.log(volume))

        curvature = float(mp.diff(energy, 0, 2))
    np.testing.assert_allclose(curvature, witness["curvature_MPa"], atol=2e-10, rtol=0)
    assert curvature < 0
    return curvature


def plot(history, models, timing, ratios, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    labels = {"SR": "SR", "NN8": r"NN$_8$"}
    colors = {"SR": "#214b79", "NN8": "#a64d54"}
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(9.2, 3.0), layout="constrained")
    for model in MODELS:
        data = history[model]
        style = "-" if model == "SR" else "--"
        ax_a.plot(data["grip_displacement_mm"], data["total_top_constraint_force_N"],
                  color=colors[model], ls=style, label=labels[model])
        if not models[model]["completed"]:
            ax_a.scatter(data["grip_displacement_mm"][-1], data["total_top_constraint_force_N"][-1],
                         marker="x", color=colors[model], zorder=3)
        count, center, low, high = timing[model].T
        ax_b.errorbar(count, center, yerr=[center - low, high - center], color=colors[model],
                      ls=style, marker="o", mfc="white", ms=4, capsize=3, label=labels[model])
    ax_a.axhline(20, color="0.35", ls=":", lw=0.8)
    ax_a.set(xlabel="Grip displacement (mm)", ylabel="Grip force (N)",
             title="A  Structural response")
    ax_b.set(xscale="log", yscale="log", xlabel="Constitutive evaluations",
             ylabel="CPU time (s)", title="B  Evaluation-count scaling")
    for axis in (ax_a, ax_b):
        axis.legend(frameon=False)
    mesh = ax_c.imshow(ratios, origin="lower", cmap="viridis",
                      norm=LogNorm(vmin=1, vmax=1000), aspect="auto")
    for i, j in np.ndindex(ratios.shape):
        value = ratios[i, j]
        ax_c.text(j, i, f"{value:.1f}" if value < 10 else f"{value:.0f}",
                  ha="center", va="center", color="white", fontsize=8)
    ax_c.set(xlabel="Neurons per hidden layer", ylabel="Hidden layers",
             xticks=range(len(WIDTHS)), xticklabels=WIDTHS,
             yticks=range(len(DEPTHS)), yticklabels=DEPTHS, title="C  Architecture cost")
    fig.colorbar(mesh, ax=ax_c, label="Time / SR", ticks=(1, 10, 100, 1000))
    fig.savefig(output, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="optional plot output (.pdf or .png)")
    args = parser.parse_args()
    verify_hashes()
    history, models = histories()
    timing = workload_timing()
    ratios, reference = architecture_timing()
    curvature = verify_diagnosis()
    if args.plot:
        plot(history, models, timing, ratios, args.plot)
    timing_ratios = timing["NN8"][:, 1] / timing["SR"][:, 1]
    print(f"Verified: NN8 last accepted force {models['NN8']['final_force_N']:.5f} N, "
          f"kernel CPU ratios {min(timing_ratios):.3f}–{max(timing_ratios):.3f}, "
          f"same-batch SR {reference/1000:.6f} us, constant-J curvature {curvature:.6f} MPa.")


if __name__ == "__main__":
    main()
