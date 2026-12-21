"""Recover grip forces, energies and stretch from the accepted native plate states."""
import argparse
import json
from pathlib import Path
import shutil

import metrics

import numpy as np
import sympy as sp

from plate import HERE, ROOT, EXAMPLE, digest, expression, load_module


def analyze(work, case):
    post = load_module("plate_recovery", EXAMPLE / "postprocess.py")
    _, x, y, psi = expression()
    invariant = sp.lambdify((x, y), (psi, psi.diff(x), psi.diff(y)), modules="numpy", cse=True)
    k = post.DYNAMIC.K

    def constitutive(model, f, energy_case=None):
        assert model == "SR"
        j = np.linalg.det(f)
        if np.any(j <= 0):
            raise ValueError("Nonpositive deformation Jacobian")
        c = f.swapaxes(-1, -2) @ f
        eye = np.eye(3)
        cinv = np.linalg.inv(c)
        i1 = np.trace(c, axis1=-2, axis2=-1)
        i2 = (i1**2 - np.einsum("...ij,...ji->...", c, c)) / 2
        w, w1, w2 = invariant(j**(-2/3)*i1, j**(-4/3)*i2)
        dyad = lambda scalar: scalar[..., None, None]
        s = dyad(2*w1*j**(-2/3))*(eye - dyad(i1/3)*cinv)
        s += dyad(2*w2*j**(-4/3))*(dyad(i1)*eye-c-dyad(2*i2/3)*cinv)
        s += dyad(k*(j-1))*cinv
        return w+k*(j-1-np.log(j)), f @ s, j

    post.DYNAMIC.constitutive = constitutive
    run = work / "plate" / case
    output = run / "analysis"
    mesh = "fine" if case == "fine" else "coarse"
    post.analyze_run(run, EXAMPLE / "inputs" / mesh, "SR", output, run / "accepted_states.bin", 20.)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["metrics"]["direct_gradient"]["points"] == 28
    assert summary["metrics"]["explicit_style_LS_area_triangles"]["points"] == 28
    assert summary["independent_internal_top_force_max_abs_delta_N"] < 1e-5
    summary["sources"]["constitutive_reconstruction_sha256"] = digest(Path(__file__))
    summary["sources"]["generation"] = json.loads((work / "generated/generation.json").read_text())
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    saved = work / "results" / case
    saved.mkdir(parents=True, exist_ok=True)
    files = ["summary.json", "history.csv", "experimental_points.csv"]
    if case == "half_step":
        files.append("path.csv")
    if case in ("coarse", "fine"):
        files += ["selected_state.npz", "path.csv", "execution.json"]
    for filename in files:
        source = run if filename == "execution.json" else output
        shutil.copyfile(source / filename, saved / filename)


def collect(work=None):
    source = work / "results" if work else HERE
    result = {}
    for case in ("coarse", "fine", "half_step", "slower"):
        result[case] = metrics.crossing(source / case)
        if work:
            run = work / "plate" / case
            result[case]["source_sha256"] = {name: metrics.sha(run / name)
                                             for name in ("job.inp", "mesh.inp", "job.sta", "accepted_states.bin")}
    result["time_step"] = metrics.time_difference(source / "coarse", source / "half_step")
    if work:
        result["solver_sha256"] = metrics.sha(work / "plate/ccx_trace")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Use a fresh plate run instead of archived CSVs")
    parser.add_argument("--output", type=Path, help="Destination for the collected summary")
    parser.add_argument("--case", choices=("coarse", "fine", "half_step", "slower", "collect"), required=True)
    args = parser.parse_args()
    if args.case == "collect":
        result = collect(args.work)
        output = args.output or ((args.work or ROOT / "build") / "structural.json")
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(output, result["time_step"])
    elif args.work is None:
        parser.error("--work is required to analyze native solver states")
    else:
        analyze(args.work, args.case)
