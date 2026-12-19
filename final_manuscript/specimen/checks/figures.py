"""Draw the matched-workload comparison and updated plate Newton panels."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "simulation/neural_symbolic_comparison_20261125/plot_comparison.py"
spec = importlib.util.spec_from_file_location("plate_plots", SOURCE)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def comparison():
    batch = HERE / "timing"
    measured = plot.load_kernel(batch / "evaluation/results.json", batch / "architecture/results.json")
    curves = {"SR": HERE.parent / "coarse/history.csv",
              "NN8": ROOT / "r3_checks/miehe_neural_main/fe/NN8/history.csv"}
    cases = []
    for name, path in curves.items():
        history = np.genfromtxt(path, delimiter=",", names=True)
        desc = {"model": name, "completed": name == "SR",
                "final_grip_displacement_mm": history["grip_displacement_mm"][-1],
                "final_force_N": history["total_top_constraint_force_N"][-1]}
        cases.append((desc, history))
    plot.render({}, cases, None, measured)
    curve = {(r["model"], r["evaluations"]): r["cpu_seconds_median"] for r in measured["evaluation_scaling"]}
    counts = sorted(n for model, n in curve if model == "SR")
    ratios = [curve["NN8", n] / curve["SR", n] for n in counts]
    sweep = measured["architecture_scaling"]
    metrics = {"evaluations": counts, "NN8_to_SR_median_ratios": ratios,
               "architecture_SR_cpu_us": measured["architecture_SR_cpu_ns_per_evaluation"]/1000,
               "architecture": [{"depth": r["depth"], "width": r["width"],
                                 "median_CPU_us": r["cpu_ns_per_evaluation"]/1000,
                                 "ratio_to_SR": r["cost_relative_to_SR"]} for r in sweep],
               "curve_sha256": {model: hashlib.sha256(path.read_bytes()).hexdigest()
                                for model, path in curves.items()}}
    (batch / "figure_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("NN8/SR range", min(ratios), max(ratios), "SR us", metrics["architecture_SR_cpu_us"],
          "smallest/largest networks", metrics["architecture"][0], metrics["architecture"][-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=["comparison", "newton"])
    args = parser.parse_args()
    if args.figure == "comparison":
        comparison()
    else:
        data = json.loads((HERE / "newton_summary.json").read_text())
        for state in data["times"]:
            state["production_updates"] = len(state["production_residuals_N"]) - 1
        plot.render_newton(data)
