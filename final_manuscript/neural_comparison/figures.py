"""Assemble the measured quadratic Fig. 7 and failure-increment SI localization."""
import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from common import HERE, ROOT, BIN, WORK, module

def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def archive():
    for phase,folder in (("evaluation","timing_evaluation"),("architecture","timing")):
        out = HERE / "timing" / phase
        out.mkdir(parents=True,exist_ok=True)
        for name in ("raw_trials.csv","evaluation_curve.csv","architecture_costs.csv","validation.json","results.json"):
            shutil.copyfile(WORK / folder / name, out / name)
    out = HERE / "fe/SR"
    out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(BIN / "coarse/analysis/history.csv",out / "history.csv")

def comparison():
    plot = module("comparison_plot",ROOT / "simulation/neural_symbolic_comparison_20261125/plot_comparison.py")
    measured = plot.load_kernel(HERE / "timing/evaluation/results.json", HERE / "timing/architecture/results.json")
    cases = []
    for model,completed in (("SR",True),("NN8",False)):
        history = np.genfromtxt(HERE / f"fe/{model}/history.csv",delimiter=",",names=True)
        item = {"model":model,"completed":completed,"final_grip_displacement_mm":history["grip_displacement_mm"][-1],
                "final_force_N":history["total_top_constraint_force_N"][-1]}
        cases.append((item,history))
    plot.render({},cases,None,measured)
    evaluation = measured["evaluation_scaling"]
    ratio = [r["cpu_seconds_median"]/next(s["cpu_seconds_median"] for s in evaluation
             if s["model"]=="SR" and s["evaluations"]==r["evaluations"]) for r in evaluation if r["model"]=="NN8"]
    arch = measured["architecture_scaling"]
    summary = {"ratios_NN8_to_SR_by_ascending_count":ratio,
               "architecture_SR_microseconds":measured["architecture_SR_cpu_ns_per_evaluation"]/1000,
               "architecture_minimum_microseconds":arch[0]["cpu_ns_per_evaluation"]/1000,
               "architecture_maximum_microseconds":arch[-1]["cpu_ns_per_evaluation"]/1000,
               "architecture_minimum_ratio":arch[0]["cost_relative_to_SR"],
               "architecture_maximum_ratio":arch[-1]["cost_relative_to_SR"]}
    (HERE / "timing/figure_metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)

def localization():
    diag=HERE / "diagnostics"
    # Use the most negative independently verified trial point and its other affected IPs.
    trials = [json.loads(f.read_text()) for f in sorted(diag.glob("trial_*.json"))]
    worst = min(trials,key=lambda r:r["models"]["NN8"]["all"]["curvature_MPa"])
    critical = read(diag / (worst["label"]+"_points.csv"))
    pts = np.array([(float(r["I1bar"]),float(r["I2bar"])) for r in critical])
    material = read(ROOT / "simulation/figure10_cann_csr/nn_cache/output/SR_output/experiment_predictions.csv")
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
    fig.savefig(ROOT/"figs/si-nn8-localization.pdf")
    plt.close(fig)
    print("Displayed trial",worst["label"], "points",pts,"calibration ceiling",offset)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",action="store_true")
    args=parser.parse_args()
    if args.archive:
        archive()
    comparison()
    localization()
