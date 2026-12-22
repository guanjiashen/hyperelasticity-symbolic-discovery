"""Check the published plate, neural and timing results against independent calculations."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SPECIMEN = HERE / "specimen"
NEURAL = HERE / "neural_comparison"
sys.path.insert(0, str(SPECIMEN))
from analyze_plate import collect
from metrics import FIELD, read


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected, name, atol=1e-10):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=atol, err_msg=name, equal_nan=False)


def path_error(folder):
    points = read(folder, "experimental_points.csv")
    covered = points["comparison_point"] == 1
    check(covered.sum(), 28, "covered positions")
    delta = points[FIELD][covered] - points["experiment_stretch"][covered]
    return float(np.sqrt(np.mean(delta**2)))


def plate(work):
    calculated = collect(work)
    reference = load(SPECIMEN / "structural.json")
    source = work / "results" if work else SPECIMEN
    results = {}
    for case in ("coarse", "fine", "half_step", "slower"):
        row, saved = calculated[case], reference[case]
        displacement = row["selection"]["grip_displacement_mm"]
        check(displacement, saved["selection"]["grip_displacement_mm"], case)
        for key in ("strain_Nmm", "kinetic_Nmm", "kinetic_percent_of_strain"):
            check(row[key], saved[key], case + " " + key)
        rmse = path_error(source / case)
        check(rmse, saved["metrics"][FIELD]["rmse"], case + " stretch")
        results[case] = {"displacement_mm_at_20_N": displacement, "path_RMSE": rmse}
    for key, value in calculated["time_step"].items():
        check(value, reference["time_step"][key], key)
    results["time_step"] = calculated["time_step"]
    # Each Newton experiment doubles the perturbation between successive probes.
    orders = []
    for state in load(SPECIMEN / "checks/newton_summary.json")["times"]:
        positive = [x for x in state["scales"] if x["epsilon_mm"] > 0]
        for small, large in zip(positive, positive[1:]):
            ratio = large["first_update_error_mm"] / small["first_update_error_mm"]
            order = np.log(ratio) / np.log(large["epsilon_mm"] / small["epsilon_mm"])
            check(order, small["p_epsilon_to_next"], "Newton order")
            orders.append(float(order))
    check(orders, [2.] * 4, "second-order convergence", atol=1e-3)
    results["archived_Newton_orders"] = orders
    return results


def sr_energy_range(diag, curvature_path):
    """Reconstruct total W from the last accepted NN8 state, without the compiled kernel."""
    model = load(HERE / "source/pysr_primary.json")
    kappa = model["bulk_modulus_MPa"]
    c1 = float(model["coefficient_I1_squared_MPa"])
    c2 = float(model["coefficient_I1_squared_over_I2_fourth_MPa"])
    accepted = load(diag / "accepted.json")
    curvature = load(curvature_path)
    states = np.genfromtxt(diag / "accepted_points.csv", delimiter=",", names=True)
    if not len(states) == accepted["points"] == curvature["points"] == 5924:
        raise ValueError("Incomplete NN8 integration-point record")
    if curvature.get("bulk_modulus_MPa") != kappa:
        raise ValueError("Stale bulk modulus in curvature record")
    x, y, jac = states["I1bar"], states["I2bar"], states["J"]
    if not all(np.all(np.isfinite(v) & (v > 0)) for v in (x, y, jac)):
        raise ValueError("Invalid invariants or volume ratio in accepted state")
    energy = c1*(x*x - 9) + c2*(x*x/y**4 - 1/9) + kappa*(jac - 1 - np.log(jac))
    bounds = [float(energy.min()), float(energy.max())]
    check(bounds, accepted["models"]["SR"]["energy_MPa"], "SR energy in accepted.json", atol=1e-12)
    check(bounds, curvature["energy_MPa"], "SR energy in curvature.json", atol=1e-12)
    check(curvature["all"]["minimum_sampled_MPa"], accepted["models"]["SR"]["sampled_min_MPa"],
          "SR minimum curvature")
    check(curvature["all"]["negative_points"], 0, "SR negative curvature count")
    check(curvature["constant_volume"]["negative_points"], 0, "isochoric SR negative curvature count")
    return bounds


def neural(work):
    runs = work or NEURAL / "fe"
    diag = (work or NEURAL) / "diagnostics"
    nn8 = runs / "NN8"
    last = load(nn8 / "execution.json")
    nn4 = runs / "NN4x2"
    if last["completed"] or not load(nn4 / "execution.json")["completed"]:
        raise ValueError("Expected failure of NN8 and completion of NN4x2")
    history = read(nn8 / "analysis" if work else nn8, "history.csv")
    force = history["total_top_constraint_force_N"][-1]
    check([last["accepted_increments"], history["time_s"][-1], force],
          [126, 0.1134, 15.8060923], "NN8 last accepted state", atol=5e-8)
    rmse = path_error(nn4 / "analysis" if work else nn4)
    check(rmse, load(NEURAL / "fe/NN4x2/summary.json")["metrics"][FIELD]["rmse"], "NN4x2")
    accepted = load(diag / "accepted.json")["models"]
    for model, minimum in (("NN8", 0.1153), ("SR", 0.2355)):
        check(accepted[model]["negative_points"], 0, model)
        check(accepted[model]["sampled_min_MPa"], minimum, model, atol=5e-5)
    counts = [load(path)["models"]["NN8"]["negative_points"] for path in sorted(diag.glob("trial_*.json"))]
    check(counts, [4, 4, 4, 0, 4, 4, 4], "trial curvature")
    modes = load(diag / "tracked_mode.json")
    negative = [m["negative_eigenvalues"] for m in modes]
    check(negative, [0, 1, 1, 0, 0, 2], "Newton spectrum")
    check([m["minimum_N_per_mm"] for m in modes],
          [m["minimum_N_per_mm"] for m in load(NEURAL / "diagnostics/tracked_mode.json")],
          "lowest eigenvalues", atol=1e-7)
    return {"NN8_last_force_N": float(force), "NN4x2_path_RMSE": rmse,
            "negative_curvature_points": counts, "negative_eigenvalues": negative}


def timings():
    base = SPECIMEN / "checks/timing"
    expected = load(base / "figure_metrics.json")
    totals = defaultdict(list)
    for row in rows(base / "evaluation/raw_trials.csv"):
        if row["phase"] == "evaluations":
            totals[row["model"], int(row["evaluations"])].append(float(row["cpu_seconds"]))
    counts = sorted(n for model, n in totals if model == "SR")
    ratios = [median(totals["NN8", n]) / median(totals["SR", n]) for n in counts]
    check(counts, expected["evaluations"], "workloads")
    check(ratios, expected["NN8_to_SR_median_ratios"], "evaluation medians")
    trials = defaultdict(list)
    for row in rows(base / "architecture/raw_trials.csv"):
        if row["phase"] == "architecture":
            trials[row["model"]].append(float(row["cpu_seconds"]) * 1e6 / int(row["evaluations"]))
    groups = defaultdict(list)
    for model in rows(base / "architecture/architecture_costs.csv"):
        times = trials[model["name"]]
        check(len(times), int(model["trials"]), "repetition count")
        check(median(times) * 1000, float(model["cpu_ns_per_evaluation_median"]), model["name"])
        if model["kind"] == "controlled_untrained":
            groups[int(model["hidden_depth"]), int(model["width"])].append(median(times))
    check(len(groups), 16, "architecture count")
    for point in expected["architecture"]:
        times = groups[point["depth"], point["width"]]
        check(len(times), 3, "seeds")
        check(median(times), point["median_CPU_us"], "architecture median")
        check(median(times) / median(trials["SR"]), point["ratio_to_SR"], "architecture ratio")
    return {"NN8_to_SR_median_ratios": ratios, "architectures": len(groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plate-work", type=Path, help="Check a newly analyzed plate run")
    parser.add_argument("--neural-work", type=Path, help="Check newly analyzed FE runs and diagnostics")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"plate": plate(args.plate_work), "neural": neural(args.neural_work),
              "archived_timings": timings()}
    archive = SPECIMEN / "checks/curvature.json"
    bounds = sr_energy_range(NEURAL / "diagnostics", archive)
    report["archived_SR_energy_MPa"] = bounds
    if args.neural_work or args.plate_work:
        diag = (args.neural_work or NEURAL) / "diagnostics"
        fresh = args.plate_work / "curvature.json" if args.plate_work else archive
        report["checked_SR_energy_MPa"] = sr_energy_range(diag, fresh)
        check(report["checked_SR_energy_MPa"], bounds, "new and archived SR energy", atol=1e-12)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
