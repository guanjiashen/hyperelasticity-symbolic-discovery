#!/usr/bin/env python3
"""Measured compiled constitutive costs: workload and controlled NN topology.

Run under WSL/Linux. Every timed operation returns complete energy, PK2
stress and consistent material tangent through the unchanged shared kernel.
Synthetic architectures are cost probes, not trained material models.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "src/calculix"
PUBLIC = ROOT / "examples/neural_timing"
K = 33.209451430092209
PROTOCOLS = {
    "evaluation": ((1, 2, 4), (4, 8, 16, 32)),
    "architecture": ((1, 2, 4, 8), (8, 16, 32, 64)),
}
SEEDS = (1729, 2718, 3141)
COUNTS = (10000, 30000, 100000, 300000, 1000000, 2000000)
TRIALS = 5
FLAGS = ("-O3", "-fPIC", "-frecursive", "-ffree-line-length-none", "-fno-lto")
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
MULT = np.array([1, 1, 1, 2, 2, 2], dtype=float)
COMMANDS = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")


def relative_path(path):
    path = Path(path).resolve()
    if path.is_relative_to(HERE):
        return (Path("run") / path.relative_to(HERE)).as_posix()
    return path.relative_to(ROOT).as_posix()


def execute(args, cwd=None):
    cwd = BUILD if cwd is None else cwd
    COMMANDS.append({"argv": [str(a) for a in args], "cwd": str(cwd)})
    completed = subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise RuntimeError(completed.stdout)
    return completed.stdout


def physical_states(count=4096):
    states = []
    for k in range(count):
        t = k / (count - 1)
        lam = .8 + 1.2 * t
        f = np.diag([lam, 1 / np.sqrt(lam), (.98 + .04 * np.sin(13*t)) / np.sqrt(lam)])
        f[0, 1] = .35 * np.sin(17*t)
        f[0, 2] = .1 * np.cos(11*t)
        f[1, 2] = .15 * np.sin(23*t)
        c = f.T @ f
        e = (c - np.eye(3)) / 2
        states.append([e[a, b] for a, b in PAIRS])
    return np.array(states)


def material_invariants(e):
    c = np.eye(3)
    for value, (a, b) in zip(e, PAIRS):
        c[a, b] += 2*value
        if a != b:
            c[b, a] += 2*value
    j = np.sqrt(np.linalg.det(c))
    i1 = np.trace(c)
    i2 = (i1*i1 - np.sum(c*c.T))/2
    return j, i1/j**(2/3), i2/j**(4/3)


def nn_energy(model, x, y, audit=False):
    values = np.array([x, y], dtype=float)
    nonlinear = linear = 0
    minimum, maximum = float("inf"), -float("inf")
    for i, layer in enumerate(model["layers"]):
        values = np.asarray(layer["weight"]) @ values + np.asarray(layer["bias"])
        if i < len(model["layers"]) - 1:
            minimum = min(minimum, float(values.min()))
            maximum = max(maximum, float(values.max()))
            linear += int(np.count_nonzero(values > 20))
            nonlinear += int(np.count_nonzero(values <= 20))
            values = np.where(values > 20, values, np.logaddexp(0, values))
    if audit:
        return {"linear": linear, "nonlinear": nonlinear,
                "preactivation_min": minimum, "preactivation_max": maximum}
    return float(values[0])


def synthetic_model(depth, width, seed):
    # Different repeatable realizations per topology; Xavier ranges prevent
    # intentional Softplus saturation or shortcuts in the controlled probes.
    rng = np.random.default_rng(np.random.SeedSequence([seed, depth, width]))
    sizes = [2] + [width] * depth + [1]
    layers = []
    for ni, no in zip(sizes[:-1], sizes[1:]):
        limit = math.sqrt(6 / (ni + no))
        layers.append({"weight": rng.uniform(-limit, limit, (no, ni)).tolist(),
                       "bias": rng.uniform(-.1, .1, no).tolist()})
    return {"format": "SOFTPLUS_INVARIANT_MLP_V1", "activation": "softplus",
            "beta": 1., "threshold": 20., "layers": layers,
            "architecture": sizes, "seed": seed, "trained": False,
            "purpose": "Controlled architecture-cost probe only; no fit or FE stability claim"}


DRIVER = """program constitutive_benchmark
  use material_kernel, only: hyperelastic_pk2
  use iso_fortran_env, only: int64,output_unit
  implicit none
  integer, parameter :: nstates=4096
  double precision, parameter :: kbulk=33.209451430092209d0
  double precision :: es(6,nstates),f(3,3),c(3,3),t,lam,w,s(6),d(6,6)
  double precision :: checksum,cpu0,cpu1,wall
  integer :: k,n,model,neval,idx,ierr,ios
  integer(int64) :: tick0,tick1,rate
  do k=1,nstates
    t=dble(k-1)/dble(nstates-1); lam=.8d0+1.2d0*t
    f=0d0; f(1,1)=lam; f(2,2)=1d0/sqrt(lam)
    f(3,3)=(.98d0+.04d0*sin(13d0*t))/sqrt(lam)
    f(1,2)=.35d0*sin(17d0*t); f(1,3)=.1d0*cos(11d0*t)
    f(2,3)=.15d0*sin(23d0*t); c=matmul(transpose(f),f)
    es(1,k)=.5d0*(c(1,1)-1d0); es(2,k)=.5d0*(c(2,2)-1d0)
    es(3,k)=.5d0*(c(3,3)-1d0); es(4,k)=.5d0*c(1,2)
    es(5,k)=.5d0*c(1,3); es(6,k)=.5d0*c(2,3)
  end do
  call system_clock(count_rate=rate)
  do
    read(*,*,iostat=ios) model,neval
    if(ios/=0.or.model<=0) exit
    checksum=0d0
    call cpu_time(cpu0); call system_clock(tick0)
    do n=1,neval
      idx=mod(n-1,nstates)+1
      call hyperelastic_pk2(model,es(:,idx),kbulk,w,s,d,ierr,.true.)
      if(ierr/=0) stop 2
      checksum=checksum+w+sum(s)+sum(d)
    end do
    call system_clock(tick1); call cpu_time(cpu1)
    wall=dble(tick1-tick0)/dble(rate)
    write(*,'(i0,",",i0,",",es24.16,",",es24.16,",",es24.16)') &
      model,neval,cpu1-cpu0,wall,checksum
    flush(output_unit)
  end do
end program constitutive_benchmark
"""


def prepare(energy):
    HERE.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    (HERE / "models").mkdir(exist_ok=True)
    generator_source = OLD / "generate_material.py"
    spec = importlib.util.spec_from_file_location("frozen_generator", generator_source)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    frozen = OLD
    if energy == "pysr":
        frozen = HERE / "frozen"
        execute([sys.executable, str(generator_source), "--energy", energy, "--output", str(frozen)])
    models = [{"id": 1, "name": "SR", "kind": "frozen", "hidden_depth": 0,
               "width": 0, "parameters": 2, "model": None}]
    for mid, name in ((2, "NN8"), (3, "NN4x2")):
        model = json.loads((PUBLIC / (name + ".json")).read_text())
        widths = [len(layer["bias"]) for layer in model["layers"][:-1]]
        models.append({"id": mid, "name": name, "kind": "frozen", "hidden_depth": len(widths),
                       "width": widths[0], "parameters": sum(len(l["bias"]) + sum(map(len, l["weight"]))
                                                               for l in model["layers"]),
                       "model": model, "original_source": relative_path(PUBLIC / (name + ".json"))})
    for depth in DEPTHS:
        for width in WIDTHS:
            for seed in SEEDS:
                model = synthetic_model(depth, width, seed)
                models.append({"id": len(models)+1, "name": f"NN_L{depth}_W{width}_S{seed}",
                               "kind": "controlled_untrained", "hidden_depth": depth,
                               "width": width, "seed": seed,
                               "parameters": (depth-1)*width*width+(depth+3)*width+1,
                               "model": model})
    code = (frozen / "invariant_models.f90").read_text()
    cases, routines = [], []
    for entry in models:
        if entry["model"] is None:
            continue
        model_path = HERE / "models" / (entry["name"] + ".json")
        save(model_path, entry["model"])
        entry["weights_file"] = relative_path(model_path)
        entry["weights_sha256"] = sha(model_path)
        if entry["id"] < 4:
            continue
        routine = f"probe_{entry['id']}_invariants"
        reference = generator.fnum(nn_energy(entry["model"], 3, 3))
        cases.append(f"  case({entry['id']})\n    call {routine}(i1,i2,w,g,h,tangent)\n    w=w-({reference})\n")
        routines.append(generator.nn_routine(routine, entry["model"]))
    assert code.count("  case default\n") == 1
    code = code.replace("  case default\n", "".join(cases) + "  case default\n")
    marker = "pure recursive subroutine nn_forward_second"
    assert code.count(marker) == 1
    code = code.replace(marker, "".join(routines) + marker)
    (HERE / "invariant_models.f90").write_text(code, encoding="utf8")
    (HERE / "material_kernel.f90").write_bytes((frozen / "material_kernel.f90").read_bytes())
    (HERE / "benchmark_driver.f90").write_text(DRIVER, encoding="utf8")
    for source in ("invariant_models.f90", "material_kernel.f90", "benchmark_driver.f90"):
        execute(["gfortran", *FLAGS, "-I", str(BUILD), "-J", str(BUILD), "-c", str(HERE/source),
                 "-o", str(BUILD/(Path(source).stem+".o"))])
    execute(["gfortran", "-shared", "-fno-lto", "invariant_models.o", "material_kernel.o",
             "-o", "libcomparison.so"])
    execute(["gfortran", "-O3", "-fno-lto", "benchmark_driver.o", "invariant_models.o",
             "material_kernel.o", "-o", "benchmark_driver"])
    reference = BUILD / "reference"
    reference.mkdir(exist_ok=True)
    for source in ("invariant_models.f90", "material_kernel.f90"):
        execute(["gfortran", *FLAGS, "-I", str(reference), "-J", str(reference), "-c", str(frozen/source),
                 "-o", str(reference/(Path(source).stem+".o"))], cwd=reference)
    execute(["gfortran", "-shared", "-fno-lto", "invariant_models.o", "material_kernel.o",
             "-o", "libreference.so"], cwd=reference)
    return models, frozen


class Library:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        self.pointer = ct.POINTER(ct.c_double)
        self.lib.material_eval.argtypes = [ct.c_int, self.pointer, ct.c_double, self.pointer,
                                           self.pointer, self.pointer, ct.POINTER(ct.c_int)]
        self.lib.invariant_eval.argtypes = [ct.c_int, ct.c_double, ct.c_double, self.pointer,
                                            self.pointer, self.pointer, ct.POINTER(ct.c_int)]

    def p(self, a):
        return a.ctypes.data_as(self.pointer)

    def material(self, model, e):
        e = np.array(e, dtype=float)
        w, s, d, ierr = np.zeros(1), np.zeros(6), np.zeros((6, 6), order="F"), ct.c_int()
        self.lib.material_eval(model, self.p(e), K, self.p(w), self.p(s), self.p(d), ct.byref(ierr))
        assert ierr.value == 0, (model, ierr.value)
        return w[0], s, d

    def invariant(self, model, x, y):
        w, g, h, ierr = np.zeros(1), np.zeros(2), np.zeros((2, 2), order="F"), ct.c_int()
        self.lib.invariant_eval(model, x, y, self.p(w), self.p(g), self.p(h), ct.byref(ierr))
        assert ierr.value == 0, (model, ierr.value)
        return w[0], g, h


def scaled_error(actual, expected):
    return float(np.linalg.norm(np.asarray(actual)-np.asarray(expected)) / max(1, np.linalg.norm(expected)))


def validate(models, energy):
    lib = Library(BUILD / "libcomparison.so")
    reference = Library(BUILD / "reference/libreference.so")
    states = physical_states()
    records = []
    for entry in models:
        mid = entry["id"]
        errors = {"frozen_output_scaled": 0., "invariant_gradient_fd_scaled": 0.,
                  "invariant_hessian_fd_scaled": 0., "stress_energy_fd_scaled": 0.,
                  "material_tangent_fd_scaled": 0., "numpy_energy_scaled": 0.}
        if energy == "pysr":
            errors["quadratic_energy_scaled"] = 0.
        for index in (0, 823, 2048, 4095):
            e = states[index]
            w, s, d = lib.material(mid, e)
            if mid <= 3:
                wr, sr, dr = reference.material(mid, e)
                errors["frozen_output_scaled"] = max(errors["frozen_output_scaled"],
                    scaled_error([w, *s, *d.flatten()], [wr, *sr, *dr.flatten()]))
            if energy == "pysr":
                j, x, y = material_invariants(e)
                iso, _, _ = lib.invariant(mid, x, y)
                errors["quadratic_energy_scaled"] = max(errors["quadratic_energy_scaled"],
                    scaled_error(w, iso + K*(j-1)**2/2))
            direction = np.array([.11, -.07, .05, .03, -.02, .04])
            step = 1.e-6
            wp, sp, _ = lib.material(mid, e+step*direction)
            wm, sm, _ = lib.material(mid, e-step*direction)
            errors["stress_energy_fd_scaled"] = max(errors["stress_energy_fd_scaled"],
                scaled_error((wp-wm)/(2*step), np.dot(s*MULT, direction)))
            errors["material_tangent_fd_scaled"] = max(errors["material_tangent_fd_scaled"],
                scaled_error((sp-sm)/(2*step), d @ (MULT*direction)))
        for x, y in ((3.1, 3.2), (5.4, 6.1), (7., 8.)):
            w, g, h = lib.invariant(mid, x, y)
            step = 2.e-5
            fd_g, fd_h = [], []
            for axis in range(2):
                point = np.array([x, y]); delta = np.zeros(2); delta[axis] = step
                wp, gp, _ = lib.invariant(mid, *(point+delta))
                wm, gm, _ = lib.invariant(mid, *(point-delta))
                fd_g.append((wp-wm)/(2*step)); fd_h.append((gp-gm)/(2*step))
            errors["invariant_gradient_fd_scaled"] = max(errors["invariant_gradient_fd_scaled"], scaled_error(fd_g, g))
            errors["invariant_hessian_fd_scaled"] = max(errors["invariant_hessian_fd_scaled"], scaled_error(np.array(fd_h).T, h))
            if entry["model"] is not None:
                expected = nn_energy(entry["model"], x, y)-nn_energy(entry["model"], 3, 3)
                errors["numpy_energy_scaled"] = max(errors["numpy_energy_scaled"], scaled_error(w, expected))
            elif energy == "pysr":
                expected = 0.017142607*(x*x-9) - 1.0762817*(x*x/y**4-1/9)
                errors["numpy_energy_scaled"] = max(errors["numpy_energy_scaled"], scaled_error(w, expected))
        assert errors["frozen_output_scaled"] < 1.e-13, (entry["name"], errors)
        assert errors["numpy_energy_scaled"] < 2.e-12, (entry["name"], errors)
        if energy == "pysr":
            assert errors["quadratic_energy_scaled"] < 2.e-12, (entry["name"], errors)
        assert max(errors.values()) < 2.e-6, (entry["name"], errors)
        records.append({"name": entry["name"], "id": mid, "errors": errors, "passed": True})
    # Record activation paths over the actual common state set; no artificial
    # claim that trained anchors use the same branch mix as synthetic probes.
    for entry in models:
        if entry["model"] is None:
            continue
        totals = {"linear": 0, "nonlinear": 0, "preactivation_min": float("inf"),
                  "preactivation_max": -float("inf")}
        for e in states[::16]:
            _, x, y = material_invariants(e)
            audit = nn_energy(entry["model"], x, y, audit=True)
            for key in ("linear", "nonlinear"):
                totals[key] += audit[key]
            totals["preactivation_min"] = min(totals["preactivation_min"], audit["preactivation_min"])
            totals["preactivation_max"] = max(totals["preactivation_max"], audit["preactivation_max"])
        entry["activation_audit_256_common_states"] = totals
    result = {"status": "PASS", "models_checked": len(records), "records": records,
              "finite_difference_scope": "Validation only; production evaluation uses analytic derivatives",
              "frozen_reference": "Original source independently compiled with the same flags",
              "material_direction": [.11, -.07, .05, .03, -.02, .04],
              "material_fd_step": 1e-6, "invariant_fd_step": 2e-5,
              "tolerance_scaled_fd": 2e-6, "all_common_states_finite_check": "Every timed call checks ierr and consumes all outputs"}
    save(HERE / "validation.json", result)
    return result


def summarize(rows):
    cpu = [r["cpu_seconds"] for r in rows]
    wall = [r["wall_seconds"] for r in rows]
    assert len(cpu) == TRIALS
    assert len({r["evaluations"] for r in rows}) == 1
    assert len({r["checksum"] for r in rows}) == 1
    count = rows[0]["evaluations"]
    return {"evaluations_per_trial": count, "trials": len(rows), "cpu_seconds_median": statistics.median(cpu),
            "cpu_seconds_min": min(cpu), "cpu_seconds_max": max(cpu),
            "wall_seconds_median": statistics.median(wall),
            "cpu_ns_per_evaluation_median": statistics.median(cpu)*1e9/count,
            "cpu_ns_per_evaluation_min": min(cpu)*1e9/count,
            "cpu_ns_per_evaluation_max": max(cpu)*1e9/count,
            "checksum": rows[0]["checksum"]}


def measure(models, cpu):
    raw_path = HERE / "raw_trials.csv"
    if raw_path.exists():
        raise RuntimeError("Raw measurements already exist; use a fresh experiment directory")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    process = subprocess.Popen(["taskset", "-c", str(cpu), str(BUILD / "benchmark_driver")],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, bufsize=1, env=env)
    rows = []
    fields = ["phase", "trial", "position", "model_id", "model", "evaluations", "cpu_seconds", "wall_seconds", "checksum"]
    with raw_path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); stream.flush()

        def call(entry, count, phase, trial, position):
            process.stdin.write(f"{entry['id']} {count}\n"); process.stdin.flush()
            line = process.stdout.readline().strip()
            if not line:
                raise RuntimeError("Benchmark subprocess failed: " + process.stderr.read())
            mid, neval, cpu_s, wall_s, checksum = line.split(",")
            assert int(mid) == entry["id"] and int(neval) == count
            row = dict(zip(fields, [phase, trial, position, int(mid), entry["name"], int(neval),
                                    float(cpu_s), float(wall_s), float(checksum)]))
            assert all(math.isfinite(row[key]) for key in ["cpu_seconds", "wall_seconds", "checksum"])
            assert row["cpu_seconds"] > 0
            writer.writerow(row); stream.flush(); rows.append(row)
            return row

        anchors = models[:3]
        for position, entry in enumerate(anchors):
            call(entry, max(COUNTS), "count_warmup", 0, position)
        for count in COUNTS:
            for trial in range(1, TRIALS+1):
                shift = (trial-1) % len(anchors)
                order = anchors[shift:] + anchors[:shift]
                for position, entry in enumerate(order):
                    call(entry, count, "evaluations", trial, position)
            print(f"Measured evaluation count {count:,}", flush=True)

        counts = {}
        for position, entry in enumerate(models):
            calibration = call(entry, 10000, "architecture_calibration", 0, position)
            count = max(4096, math.ceil((.065/calibration["cpu_seconds"]*10000)/4096)*4096)
            while True:
                confirmation = call(entry, count, "architecture_warmup", 0, position)
                if confirmation["cpu_seconds"] >= .045:
                    break
                count *= 2
            counts[entry["id"]] = count
        pending = list(models)
        generation = 0
        while pending:
            generation += 1
            for trial in range(1, TRIALS+1):
                shift = (trial-1) % len(pending)
                order = pending[shift:] + pending[:shift]
                for position, entry in enumerate(order):
                    call(entry, counts[entry["id"]], "architecture", trial, position)
                print(f"Architecture round {generation}, trial {trial}/{TRIALS} completed", flush=True)
            too_short = []
            for entry in pending:
                selected = [r for r in rows if r["phase"] == "architecture" and r["model_id"] == entry["id"]
                            and r["evaluations"] == counts[entry["id"]]]
                if min(r["cpu_seconds"] for r in selected) < .03:
                    counts[entry["id"]] *= 2
                    too_short.append(entry)
            pending = too_short
        process.stdin.write("0 0\n"); process.stdin.flush(); process.stdin.close()
        assert process.wait(timeout=10) == 0, process.stderr.read()
    curve = []
    for entry in anchors:
        for count in COUNTS:
            selected = [r for r in rows if r["phase"] == "evaluations" and r["model_id"] == entry["id"]
                        and r["evaluations"] == count]
            curve.append({"model": entry["name"], "model_id": entry["id"], **summarize(selected)})
    architecture = []
    for entry in models:
        selected = [r for r in rows if r["phase"] == "architecture" and r["model_id"] == entry["id"]
                    and r["evaluations"] == counts[entry["id"]]]
        result = {k: entry[k] for k in ("id", "name", "kind", "hidden_depth", "width", "parameters")}
        if "seed" in entry:
            result["seed"] = entry["seed"]
        result.update(summarize(selected))
        assert result["cpu_seconds_min"] >= .03
        architecture.append(result)
    with (HERE/"evaluation_curve.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve[0])); writer.writeheader(); writer.writerows(curve)
    all_keys = list(architecture[-1])
    with (HERE/"architecture_costs.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_keys); writer.writeheader(); writer.writerows(architecture)
    return {"evaluation_curve": curve, "architecture_costs": architecture,
            "raw_rows_including_calibration_and_warmup": len(rows)}


def main():
    global HERE, BUILD, DEPTHS, WIDTHS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="architecture",
                        help="Figure 7B evaluation batch or Figure 7C architecture batch")
    parser.add_argument("--output", type=Path, required=True, help="new directory for regenerated benchmarks")
    parser.add_argument("--energy", choices=("pysr", "laurent"), default="laurent",
                        help="pysr for the current Fig. 7; laurent for the earlier frozen benchmark")
    parser.add_argument("--cpu", type=int, help="logical CPU to pin the compiled workload to")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("Run with WSL/Linux python3 and gfortran")
    HERE = args.output.resolve()
    BUILD = HERE / "build"
    DEPTHS, WIDTHS = PROTOCOLS[args.protocol]
    HERE.mkdir(parents=True, exist_ok=True)
    if any(HERE.iterdir()):
        parser.error("choose an empty output directory for a new run")
    started = time.monotonic()
    models, frozen = prepare(args.energy)
    print(f"Compiled {len(models)} models; checking correctness", flush=True)
    if args.prepare_only:
        return
    validation = validate(models, args.energy)
    manifest = [{k: v for k, v in entry.items() if k != "model"} for entry in models]
    save(HERE/"models_manifest.json", manifest)
    print("All frozen-output, energy, gradient and Hessian checks passed", flush=True)
    if args.validate_only:
        return
    affinity = sorted(os.sched_getaffinity(0))
    if args.cpu is not None and args.cpu not in affinity:
        parser.error("requested CPU is outside this process's CPU affinity")
    cpu = args.cpu if args.cpu is not None else (1 if 1 in affinity else affinity[0])
    measured = measure(models, cpu)
    all_sources = [Path(__file__), HERE/"invariant_models.f90", HERE/"material_kernel.f90",
                   HERE/"benchmark_driver.f90", OLD/"generate_material.py", frozen/"invariant_models.f90",
                   frozen/"material_kernel.f90", BUILD/"libcomparison.so", BUILD/"benchmark_driver",
                   BUILD/"reference/libreference.so", PUBLIC/"NN8.json", PUBLIC/"NN4x2.json"]
    all_sources += list((HERE/"models").glob("*.json"))
    result = {"schema": "compiled_material_workload_and_architecture_cost_v1", "status": "PASS",
              "energy_configuration": args.energy,
              "completed_utc": datetime.now(timezone.utc).isoformat(), "elapsed_wall_s": time.monotonic()-started,
              "scope": "Complete energy + PK2 stress + consistent material tangent at a material point",
              "calls_are_not_flops": True, "state_count": 4096,
              "states": "Identical positive-J stretch/shear states as archived complete-kernel benchmark",
              "threads": 1, "cpu_affinity": [cpu], "trials": TRIALS,
              "timing": "CPU_TIME and SYSTEM_CLOCK inside compiled loop; setup, Python, compilation and I/O excluded",
              "count_curve_actual_evaluations": list(COUNTS),
              "architecture_grid": {"depths": list(DEPTHS), "widths": list(WIDTHS), "seeds": list(SEEDS),
                                    "trained": False, "minimum_recorded_trial_cpu_s": .03},
              "model_order": "Cyclic rotation within each trial; every raw measurement retained",
              "compile_flags": list(FLAGS), "no_lto": True, "all_outputs_consumed": True,
              "compile_commands": COMMANDS, "compiler": execute(["gfortran", "--version"]).splitlines()[0],
              "platform": platform.platform(), "cpu_info": execute(["lscpu"]),
              "python": platform.python_version(), "numpy": np.__version__,
              "validation": {"status": validation["status"], "models_checked": validation["models_checked"],
                             "report": relative_path(HERE/"validation.json")},
              "models": manifest, **measured,
              "source_sha256": {relative_path(p): sha(p) for p in all_sources},
              "output_sha256": {relative_path(HERE/p): sha(HERE/p) for p in ["raw_trials.csv", "evaluation_curve.csv",
                                    "architecture_costs.csv", "validation.json", "models_manifest.json"]},
              "interpretation": "Synthetic architecture probes quantify compiled evaluation cost only; no fit or FE stability claims. Absolute kernel times are not total FE speedups."}
    save(HERE/"results.json", result)
    print(json.dumps({"status": "PASS", "models": len(models), "curve_points": len(result["evaluation_curve"]),
                      "architecture_points": len(result["architecture_costs"]),
                      "elapsed_wall_s": result["elapsed_wall_s"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
