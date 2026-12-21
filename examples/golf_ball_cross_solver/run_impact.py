"""Solve or postprocess the two impact meshes using independent work directories."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from compare import (ARCHIVE, COMPARISON_METRICS, FIELDS_COLUMNS, HISTORY_COLUMNS,
                     calculate_metrics, read_numeric_csv, read_radioss_history)

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(folder, label, command, env):
    with (folder / (label + ".log")).open("w") as stream:
        subprocess.run(command, env=env, cwd=folder, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_radioss(work, meshes):
    root = Path(os.environ["OPENRADIOSS_ROOT"]).resolve()
    tools = root / "exec"
    library = work / ("material_" + "_".join(meshes))
    shutil.copytree(HERE / "generated/SR", library, ignore=shutil.ignore_patterns("*.so", "*.log"))
    env = dict(os.environ, OPENRADIOSS_ROOT=str(root), OMP_NUM_THREADS="4", OMP_PROC_BIND="true",
               OMP_PLACES="cores", OMP_STACKSIZE="400m", RAD_CFG_PATH=str(root / "hm_cfg_files"),
               LD_LIBRARY_PATH=str(root / "extlib/hm_reader/linux64") + ":" + os.getenv("LD_LIBRARY_PATH", ""))
    execute(library, "build", ["bash", "build.sh"], env)
    for mesh in meshes:
        folder = work / mesh
        folder.mkdir()
        for name in ("core.meta", "cover.meta"):
            shutil.copyfile(HERE / name, folder / name)
        for deck in ("CASE_0000.rad", "CASE_0001.rad"):
            shutil.copyfile(HERE / "inputs_openradioss" / mesh / deck, folder / deck)
        for step, phase in enumerate(("starter", "engine")):
            deck = f"CASE_{step:04d}.rad"
            execute(folder, phase, [tools / (phase + "_linux64_gf"), "-dylib",
                                    library / "libraduser_sympy.so", "-i", deck], env)
        if "NORMAL TERMINATION" not in (folder / "CASE_0001.out").read_text():
            raise ValueError(f"OpenRadioss did not finish {mesh}")
        execute(folder, "convert", [tools / "th_to_csv_linux64_gf", "CASET01", "CASET01"], env)


def run_dyna(work, meshes):
    solver = Path(os.environ["LS_DYNA_SMP"]).resolve(strict=True)
    for mesh in meshes:
        folder = work / mesh
        folder.mkdir(parents=True)
        shutil.copyfile(HERE / "inputs" / mesh / "main.k", folder / "main.k")
        execute(folder, "solver", [solver, "i=main.k", "memory=80m", "ncpu=8"],
                dict(os.environ, OMP_NUM_THREADS="8"))
        log = (folder / "solver.log").read_text(errors="replace")
        if not re.search(r"\b" + r"\s*".join("normaltermination") + r"\b", log, re.I):
            raise ValueError(f"LS-DYNA did not finish {mesh}")


def extract_radioss(folder, mesh, output):
    from postprocessing import analyze
    analyze.HERE = folder
    analyze.CONVERTER = Path(os.environ["OPENRADIOSS_ROOT"]).resolve() / "exec/anim_to_vtk_linux64_gf"
    deck = HERE / "inputs_openradioss" / mesh
    for name in ("CASE_0000.rad", "CASE_0001.rad", "core.meta", "cover.meta"):
        if digest(folder / name) != digest((HERE if name.endswith(".meta") else deck) / name):
            raise ValueError(f"{mesh} differs in {name}")
    if "NORMAL TERMINATION" not in (folder / "CASE_0001.out").read_text():
        raise ValueError("An incomplete engine history cannot be compared")
    output.mkdir(parents=True, exist_ok=True)
    raw = folder / "CASET01.csv"
    series = read_radioss_history(raw, digest(raw))
    np.savetxt(output / "history.csv", series, delimiter=",", comments="", header=",".join(HISTORY_COLUMNS))
    with np.load(deck / "geometry.npz") as geo:
        size = len(geo["points"])
    frames = sorted(folder.glob("CASEA[0-9][0-9][0-9]"))
    if len(frames) != 41:
        raise ValueError(f"Expected 41 frames, got {len(frames)}")
    times, diameter, sections = [], [], []
    for source in frames:
        k = int(source.name[-3:])
        time, points, cells, parts, stress, ids = analyze.vtk("CASE", k)
        ball = (ids >= 1) & (ids <= size)
        if ball.sum() != size or not np.isfinite(points).all() or not np.isfinite(stress).all():
            raise ValueError(f"Invalid frame {k} in {mesh}")
        times.append(time * 1000)
        diameter.append(np.ptp(points[ball, 2]))
        if k in (1, 6, 10, 22, 28):
            sections.append((times[-1], points, cells, stress, ids))
    np.savetxt(output / "fields.csv", np.column_stack([times, diameter]), delimiter=",",
               comments="", header=",".join(FIELDS_COLUMNS))
    np.savez_compressed(output / "frames.npz", time_ms=[s[0] for s in sections],
                        points_mm=[s[1] for s in sections], connectivity=sections[0][2],
                        von_mises_MPa=[s[3] for s in sections], node_ids=sections[0][4])


def compare_series(source, mesh, model):
    prefix = "lsdyna" if model == "AB" else "radioss"
    original = ARCHIVE / mesh
    differences, inputs = {}, []
    for name, columns in (("history", HISTORY_COLUMNS), ("fields", FIELDS_COLUMNS)):
        current = read_numeric_csv(source / f"{name}.csv", columns)
        reference = read_numeric_csv(original / f"{prefix}_{name}.csv", columns)
        if model == "SR" and name == "fields":
            # The reference diameter table uses nominal output requests. VTK
            # uses the actual cycle time, at most one explicit step later.
            schedule = np.arange(41) * 0.025
            np.testing.assert_allclose(reference[:, 0], schedule, atol=1e-12, rtol=0)
            np.testing.assert_allclose(current[:, 0], schedule, atol=2.5e-5 + 1e-12, rtol=0)
            np.testing.assert_allclose(current[:, 1], reference[:, 1], atol=1e-8, rtol=1e-9)
        else:
            np.testing.assert_allclose(current, reference, atol=1e-8, rtol=1e-9)
        differences[name] = {"rows": len(current), "max_abs_error":
                             dict(zip(columns, np.max(abs(current - reference), axis=0).tolist()))}
        inputs.append(current)
    return {"differences": differences, "metrics": calculate_metrics(*inputs)}


def compare_one(source, mesh, model):
    result = compare_series(source, mesh, model)
    original = ARCHIVE / mesh
    differences = result["differences"]
    with np.load(source / ("fields.npz" if model == "AB" else "frames.npz")) as a, \
            np.load(original / "section_frames.npz") as b:
        target = b[model + "_time_ms"]
        indices = [np.argmin(abs(a["time_ms"] - time)) for time in target]
        np.testing.assert_array_equal(a["connectivity"], b[model + "_cells"])
        if model == "SR":
            np.testing.assert_array_equal(a["node_ids"], b["SR_node_ids"])
        for key, suffix in (("time_ms", "time_ms"), ("points_mm", "points_mm"),
                            ("von_mises_MPa", "stress_MPa")):
            x, y = a[key][indices], b[model + "_" + suffix]
            np.testing.assert_allclose(x, y, atol=1e-8, rtol=1e-9)
            differences["frame_max_abs_error_" + key] = float(np.max(abs(x - y)))
    return result


def check_bundle():
    root = HERE.parents[1] / "data/reproduction/impact"
    saved = json.loads((root / "checks.json").read_text())
    provenance = json.loads((ARCHIVE / "provenance.json").read_text())
    for mesh in ("coarse", "fine"):
        result = saved[mesh]
        for name, reference in result["input_sha256"].items():
            kind = "inputs" if name == "main.k" else "inputs_openradioss"
            if digest(HERE / kind / mesh / name) != reference:
                raise ValueError(f"Unexpected {name} for {mesh}")
        if result["raw_sha256"]["CASET01.csv"] != provenance[mesh]["OpenRadioss"]["history_sha256"]:
            raise ValueError(f"Unexpected raw history for {mesh}")
        for folder, name, model in (("dyna", "LS_DYNA", "AB"), ("sr", "OpenRadioss", "SR")):
            fresh = compare_series(root / folder / mesh, mesh, model)
            for key, value in fresh["metrics"].items():
                np.testing.assert_allclose(value, result[name]["metrics"][key], atol=1e-10, rtol=1e-10)
            for key in ("history", "fields"):
                if fresh["differences"][key] != result[name]["differences"][key]:
                    raise ValueError(f"Unexpected {key} residuals for {mesh} {name}")
    print("Verified the four rerun histories, diameter series, input hashes and metrics.")


def compare_runs(work, output):
    report = {}
    table = []
    for mesh in ("coarse", "fine"):
        sim = work / "rad" / mesh
        ref = work / "ls" / mesh
        if digest(ref / "main.k") != digest(HERE / "inputs" / mesh / "main.k"):
            raise ValueError("LS-DYNA deck mismatch")
        ab = compare_one(work / "dyna" / mesh, mesh, "AB")
        sr = compare_one(work / "sr" / mesh, mesh, "SR")
        report[mesh] = dict(LS_DYNA=ab, OpenRadioss=sr,
                            input_sha256={name: digest(path) for name, path in
                                          [("main.k", ref / "main.k"), ("CASE_0000.rad", sim / "CASE_0000.rad"),
                                           ("CASE_0001.rad", sim / "CASE_0001.rad")]},
                            raw_sha256={name: digest(path) for name, path in
                                        [("CASET01.csv", sim / "CASET01.csv"), ("matsum", ref / "matsum"),
                                         ("rcforc", ref / "rcforc"), ("glstat", ref / "glstat")]})
        for quantity in COMPARISON_METRICS:
            a, b = ab["metrics"][quantity], sr["metrics"][quantity]
            table.append([mesh, quantity, a, b, 100 * (b / a - 1)])
    with (ARCHIVE / "comparison.csv").open() as stream:
        rows = csv.reader(stream)
        header = next(rows)
        for row, original in zip(table, rows, strict=True):
            if row[:2] != original[:2]:
                raise ValueError("Metric order changed")
            np.testing.assert_allclose(row[2:], np.array(original[2:], float), atol=1e-9, rtol=1e-9)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([header, *table])
    (output / "checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Both solvers, both meshes, all time series, five frames per run and 12 metrics passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["radioss", "lsdyna", "extract-sr", "extract-ab", "compare", "check"])
    parser.add_argument("--work", type=Path)
    parser.add_argument("--mesh", choices=["coarse", "fine"], action="append")
    args = parser.parse_args()
    if args.stage == "check":
        check_bundle()
        sys.exit(0)
    if args.work is None:
        parser.error("--work is required for a fresh run")
    root = args.work.resolve()
    meshes = args.mesh or ("coarse", "fine")
    if args.stage == "radioss":
        run_radioss(root / "rad", meshes)
    elif args.stage == "lsdyna":
        run_dyna(root / "ls", meshes)
    elif args.stage == "compare":
        compare_runs(root, root / "checked")
    else:
        for mesh in meshes:
            if args.stage == "extract-sr":
                extract_radioss(root / "rad" / mesh, mesh, root / "sr" / mesh)
            else:
                subprocess.run([sys.executable, HERE / "postprocess_lsdyna.py", root / "ls" / mesh,
                                root / "dyna" / mesh, "--fields-npz"], check=True)
