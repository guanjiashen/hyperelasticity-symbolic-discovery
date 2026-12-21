"""Draw the logarithmic-volume comparison, Newton probes and SI localization."""
import csv
import json
import hashlib
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from common import HERE, ROOT
import plot_comparison as plot

CHECKS = HERE.parent / "specimen/checks"


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def comparison(output):
    batch = CHECKS / "timing"
    measured = plot.load_kernel(batch / "evaluation/results.json", batch / "architecture/results.json")
    curves = {"SR": CHECKS.parent / "coarse/history.csv",
              "NN8": HERE / "fe/NN8/history.csv"}
    cases = []
    for name, path in curves.items():
        history = np.genfromtxt(path, delimiter=",", names=True)
        desc = {"model": name, "completed": name == "SR",
                "final_grip_displacement_mm": history["grip_displacement_mm"][-1],
                "final_force_N": history["total_top_constraint_force_N"][-1]}
        cases.append((desc, history))
    plot.render(cases, measured, output)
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
    (output / "figure_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("NN8/SR range", min(ratios), max(ratios), "SR us", metrics["architecture_SR_cpu_us"],
          "smallest/largest networks", metrics["architecture"][0], metrics["architecture"][-1])


def localization(output):
    diag=HERE / "diagnostics"
    # Use the most negative independently verified trial point and its other affected IPs.
    trials = [json.loads(f.read_text()) for f in sorted(diag.glob("trial_*.json"))]
    worst = min(trials,key=lambda r:r["models"]["NN8"]["all"]["curvature_MPa"])
    critical = read(diag / (worst["label"]+"_points.csv"))
    pts = np.array([(float(r["I1bar"]),float(r["I2bar"])) for r in critical])
    material = read(ROOT / "data/figure_data/current/figure2/experiment_predictions.csv")
    plt.rcdefaults()
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,(a,b)=plt.subplots(1,2,figsize=(6.48,2.28),gridspec_kw={"width_ratios":[1.32,1]})
    fig.subplots_adjust(left=.088,right=.98,bottom=.22,top=.84,wspace=.41)
    for mode,color in zip(["UT","PS","ET"],["#245784","#168176","#94601f"]):
        subset=[r for r in material if r["mode"]==mode]
        x,y=np.array([(float(r["I1"]),float(r["I2"])) for r in subset]).T
        a.plot(x,y,"o-",ms=2.7,lw=1,color=color,label=mode)
    line=np.array([3.,8.5])
    offset=max(float(r["I1"])-float(r["I2"]) for r in material)
    assert np.all(pts[:,0]-pts[:,1]>offset)
    a.plot(line,line-offset,ls="--",color="#4d5664",lw=.7)
    a.scatter(*pts.T,s=35,marker="x",c="#ba312d",lw=1.5,label=f"{len(pts)} trial points")
    a.set(xlabel=r"$\bar I_1$",ylabel=r"$\bar I_2$",ylim=(2,16))
    a.legend(frameon=False,loc="upper left",fontsize=7,ncol=2,handlelength=1.3,columnspacing=1)
    a.set_title("A    Calibration and critical trial states",loc="left",weight="bold",fontsize=9)
    modes=json.loads((diag/"tracked_mode.json").read_text())
    for row in modes:
        i,y=row["update"],row["element_5868_mode_squared_norm_fraction"]
        if y is not None:
            b.bar(i,y,color="#35689a",width=.58)
            b.text(i,y+.018,f"{y:.1%}",ha="center",fontsize=7)
        else:
            b.text(i,.024,"None",ha="center",fontsize=6.5)
    b.set(xlabel="Newton update",ylabel="Squared mode norm share",xticks=[r["update"] for r in modes],ylim=(0,.8),xlim=(.4,len(modes)+.6))
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_title("B    Nodes of element 5868",loc="left",weight="bold",fontsize=9)
    fig.savefig(output/"si-nn8-localization.pdf")
    plt.close(fig)
    print("Displayed trial",worst["label"], "points",pts,"calibration ceiling",offset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", nargs="?", choices=["comparison", "newton", "localization", "all"],
                        default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "build/figures")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.figure in ("all", "newton"):
        data = json.loads((CHECKS / "newton_summary.json").read_text())
        for state in data["times"]:
            state["production_updates"] = len(state["production_residuals_N"]) - 1
        plot.render_newton(data, args.output)
    if args.figure in ("all", "comparison"):
        comparison(args.output)
    if args.figure in ("all", "localization"):
        localization(args.output)


if __name__ == "__main__":
    main()
