"""Verify the final Figure 7 and Figure S5 archives and optionally plot them."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import mpmath as mp
import numpy as np

from run_fe import read_status


HERE = Path(__file__).resolve().parent
MODELS = ("SR", "NN8")
DEPTHS = (1, 2, 4, 8)
WIDTHS = (8, 16, 32, 64)
OBSERVATIONS = HERE.parent / "perforated_specimen/inputs/coarse/zhan_fig11_experiment.csv"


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
    models = {}
    histories = {}
    observations = np.genfromtxt(OBSERVATIONS, delimiter=",", names=True)
    observed = dict(zip(observations["path_position_mm"], observations["maximum_principal_stretch"]))
    for summary in load_json("fe/summary.json")["models"]:
        model = summary["model"]
        models[model] = summary
        data = np.genfromtxt(HERE / f"fe/{model.lower()}_history.csv", delimiter=",", names=True)
        histories[model] = data
        assert np.all(np.diff(data["time_s"]) > 0)
        assert len(data) == summary["accepted_increments"] + 1
        np.testing.assert_allclose(
            [data["time_s"][-1], data["grip_displacement_mm"][-1],
             data["total_top_constraint_force_N"][-1]],
            [summary["last_accepted_time_s"], summary["final_grip_displacement_mm"],
             summary["final_force_N"]],
            rtol=0, atol=1e-10,
        )
        status = read_status(HERE / f"fe/{model.lower()}.sta")
        assert all(value == summary[key] for key, value in status.items())
        if summary["completed"]:
            assert status["failed_increment"] is None
            force = data["total_top_constraint_force_N"]
            upper = np.flatnonzero(force >= 20)[0]
            assert upper > 0
            bracket = slice(upper - 1, upper + 1)
            selected = summary["state_selection_20N"]
            np.testing.assert_allclose(force[bracket], selected["bracket_force_N"], rtol=0, atol=1e-10)
            weight = (20 - force[upper - 1]) / (force[upper] - force[upper - 1])
            grip = data["grip_displacement_mm"][bracket] @ [1 - weight, weight]
            np.testing.assert_allclose(grip, selected["grip_displacement_mm"], rtol=0, atol=1e-10)
            points = np.genfromtxt(HERE / f"fe/{model.lower()}_predictions_20n.csv", delimiter=",", names=True)
            assert len(points) == 28
            measured = np.array([observed[s] for s in points["s_mm"]])
            for method, metrics in summary["path_metrics_20N"].items():
                rmse = np.sqrt(np.mean((points[method] - measured)**2))
                np.testing.assert_allclose(rmse, metrics["rmse"], rtol=1e-13, atol=0)
        else:
            assert status["failed_increment"] is not None
    assert set(models) == {"SR", "NN8", "NN4x2"}
    assert all(models[model]["completed"] and models[model]["accepted_increments"] == 200
               for model in ("SR", "NN4x2"))
    assert not models["NN8"]["completed"] and models["NN8"]["accepted_increments"] == 126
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
            trials[row["model"], int(row["evaluations"])].append(float(row["cpu_seconds"]))
    costs = defaultdict(list)
    reference = None
    for archived in load_json("timing/architecture_summary.json")["architecture_costs"]:
        count = archived["evaluations_per_trial"]
        series = trials[archived["name"], count]
        assert len(series) == archived["trials"] == 5
        cost = median(series) * 1e9 / count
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


def verify_witness(witness, bulk, network=None):
    """Differentiate the scalar energy along one archived rank-one direction."""
    with mp.workdps(60):
        deformation = mp.matrix(witness["F"])
        outer = mp.matrix(witness["polarization_a"]) * mp.matrix(witness["reference_direction_N"]).T

        def energy(t):
            current = deformation + t * outer
            tensor = current.T * current
            volume = mp.det(current)
            tr = sum(tensor[i, i] for i in range(3))
            second = (tr**2 - sum(value**2 for value in tensor)) / 2
            x, y = tr / volume**(mp.mpf(2) / 3), second / volume**(mp.mpf(4) / 3)
            if network is None:
                isochoric = mp.mpf("0.017142607") * (x*x - 9) - mp.mpf("1.0762817") * (x*x/y**4 - mp.mpf(1)/9)
            else:
                values = [x, y]
                for i, layer in enumerate(network["layers"]):
                    values = [mp.mpf(bias) + sum(mp.mpf(w) * v for w, v in zip(weights, values))
                              for weights, bias in zip(layer["weight"], layer["bias"])]
                    if i < len(network["layers"]) - 1:
                        values = [value if value > network["threshold"] else mp.log1p(mp.exp(value))
                                  for value in values]
                isochoric = values[0]
            return isochoric + bulk * (volume - 1)**2 / 2

        curvature = float(mp.diff(energy, 0, 2))
    np.testing.assert_allclose(curvature, witness["curvature_MPa"], atol=2e-10, rtol=0)
    return curvature


def verify_diagnosis():
    accepted = load_json("diagnostics/accepted.json")
    points = np.genfromtxt(HERE / "diagnostics/accepted_points.csv", delimiter=",", names=True)
    assert len(points) == accepted["points"] == 5924
    assert accepted["directions"] == 262
    assert np.all(points["NN8_sampled_minimum_MPa"] > 0)
    assert np.all(points["NN8_constant_volume_minimum_MPa"] > 0)
    neural = accepted["models"]["NN8"]
    np.testing.assert_allclose(points["NN8_sampled_minimum_MPa"].min(), neural["sampled_min_MPa"])
    sr = load_json("diagnostics/sr_accepted.json")
    assert sr["points"] == len(points) and sr["sampled_directions"] == accepted["directions"]
    for name in ("J_range", "I1bar_range", "I2bar_range"):
        np.testing.assert_allclose(sr[name], accepted[name], rtol=1e-13, atol=0)

    bulk = load_json("fe/summary.json")["controls"]["bulk_modulus_MPa"]
    model = load_json("../neural_timing/NN8.json")
    trials = []
    curvatures = []
    counts = []
    for index in range(1, 7):
        label = f"trial_{index:02d}"
        trial = load_json(f"diagnostics/{label}.json")["models"]["NN8"]
        affected = load_csv(f"diagnostics/{label}_points.csv")
        assert len(affected) == trial["negative_points"]
        assert {int(row["element_id"]) for row in affected} <= {5867, 5868}
        assert all(float(row["NN8_sampled_minimum_MPa"]) < -1e-8 for row in affected)
        counts.append(len(affected))
        trials.append(affected)
        curvatures.append(trial["all"]["curvature_MPa"])
        for direction in ("all", "constant_volume"):
            assert verify_witness(trial[direction], bulk, model) < 0
    assert counts == [2, 4, 4, 4, 4, 4]
    worst = int(np.argmin(curvatures))
    assert worst == 4
    critical = trials[worst]
    assert {(int(row["element_id"]), int(row["integration_point"])) for row in critical} == {
        (element, point) for element in (5867, 5868) for point in (1, 2)
    }
    for direction in ("all", "constant_volume"):
        assert verify_witness(neural[direction], bulk, model) > 0
        assert sr[direction]["negative_points"] == 0
        assert verify_witness(sr[direction]["witness"], bulk) > 0

    calibration = load_csv("diagnostics/calibration_invariants.csv")
    max_difference = max(float(row["I1"]) - float(row["I2"]) for row in calibration)
    assert all(float(row["I1bar"]) - float(row["I2bar"]) > max_difference for row in critical)
    tangent = load_json("diagnostics/tracked_mode.json")
    assert [row["update"] for row in tangent] == [1, 2, 3, 4, 5]
    assert all(row["increment"] == 127 for row in tangent)
    assert [row["update"] for row in tangent if row["minimum_N_per_mm"] < 0] == [3, 5]
    assert [row["negative_eigenvalues"] for row in tangent] == [0, 0, 1, 0, 1]
    assert [row["update"] for row in tangent
            if row["element_5868_mode_squared_norm_fraction"] is not None] == [3, 5]
    return calibration, critical, max_difference, tangent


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
                  ha="center", va="center", color="black" if mesh.norm(value) > .68 else "white", fontsize=8)
    ax_c.set(xlabel="Neurons per hidden layer", ylabel="Hidden layers",
             xticks=range(len(WIDTHS)), xticklabels=WIDTHS,
             yticks=range(len(DEPTHS)), yticklabels=DEPTHS, title="C  Architecture cost")
    fig.colorbar(mesh, ax=ax_c, label="Time / SR", ticks=(1, 10, 100, 1000))
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_si(calibration, critical, max_difference, tangent, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (states, modes) = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    for mode, color in zip(("UT", "PS", "ET"), ("#245784", "#168176", "#94601f")):
        x, y = np.array([(float(row["I1"]), float(row["I2"])) for row in calibration
                         if row["mode"] == mode]).T
        states.plot(x, y, "o-", ms=2.7, lw=1, color=color, label=mode)
    line = np.array([3., 8.5])
    states.plot(line, line - max_difference, ls="--", color="#4d5664", lw=.8)
    x, y = np.array([(float(row["I1bar"]), float(row["I2bar"])) for row in critical]).T
    states.scatter(x, y, s=35, marker="x", color="#ba312d", label=f"{len(critical)} trial points")
    states.set(xlabel=r"$\bar{I}_1$", ylabel=r"$\bar{I}_2$", ylim=(2, 16),
               title="A  Calibration and critical trial states")
    states.legend(frameon=False, loc="upper left", ncol=2, fontsize="small")

    for row in tangent:
        index = row["update"]
        fraction = row["element_5868_mode_squared_norm_fraction"]
        if fraction is None:
            modes.text(index, .025, "None", ha="center", fontsize="small")
        else:
            modes.bar(index, fraction, width=.6, color="#35689a")
            modes.text(index, fraction + .025, f"{fraction:.1%}", ha="center", fontsize="small")
    modes.set(xlabel="Newton update", ylabel="Squared mode norm share", xticks=range(1, 6),
              xlim=(.4, 5.6), ylim=(0, .6), title="B  Nodes of element 5868")
    modes.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(output, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="optional Figure 7 output (.pdf or .png)")
    parser.add_argument("--plot-si", type=Path, help="optional Figure S5 output (.pdf or .png)")
    args = parser.parse_args()
    verify_hashes()
    history, models = histories()
    timing = workload_timing()
    ratios, reference = architecture_timing()
    localization = verify_diagnosis()
    measured = load_json("timing/figure_metrics.json")
    for model in MODELS:
        np.testing.assert_array_equal(timing[model][:, 0], measured["evaluations"])
        path = HERE / f"fe/{model.lower()}_history.csv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == measured["curve_sha256"][model]
    timing_ratios = timing["NN8"][:, 1] / timing["SR"][:, 1]
    np.testing.assert_allclose(timing_ratios, measured["NN8_to_SR_median_ratios"], rtol=1e-13, atol=0)
    np.testing.assert_allclose(reference / 1000, measured["architecture_SR_cpu_us"], rtol=1e-13, atol=0)
    for row in measured["architecture"]:
        ratio = ratios[DEPTHS.index(row["depth"]), WIDTHS.index(row["width"])]
        np.testing.assert_allclose(ratio, row["ratio_to_SR"], rtol=1e-13, atol=0)
    if args.plot:
        plot(history, models, timing, ratios, args.plot)
    if args.plot_si:
        plot_si(*localization, args.plot_si)
    print(f"Verified: NN8 last accepted force {models['NN8']['final_force_N']:.5f} N, "
          f"kernel CPU ratios {min(timing_ratios):.3f}–{max(timing_ratios):.3f}, "
          f"same-batch SR {reference/1000:.6f} us, negative Newton modes in updates 3 and 5.")


if __name__ == "__main__":
    main()
