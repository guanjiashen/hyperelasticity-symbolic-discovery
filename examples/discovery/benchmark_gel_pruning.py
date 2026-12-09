"""Reproducible scalar evaluation costs of Polymer-gel pruned energies.

Run after ``gel_pruning_tolerance.py``. On Windows, GCC is invoked in the
installed Ubuntu-24.04 WSL distribution; on Linux, the native GCC is used.
All models use expanded additive energies, identical symbolic differentiation,
reciprocal sharing, CSE, integer-power lowering, and compiler flags. Timings
cover only scalar energy/derivative calls, not finite-element assembly or solves.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

import numpy as np
import sympy as sp
from sympy.printing.c import C99CodePrinter

from paths import FIGURE2, FIGURE4, OUTPUT as OUT, ROOT

WORK = OUT / "gel_benchmark"
SOURCE = FIGURE4 / "gel_pruning_tolerance.json"
DATA = FIGURE2 / "fig3_yohsuke_predictions.csv"
OUTPUT = OUT / "gel_pruning_efficiency.json"
I1, I2 = sp.symbols("I1 I2")
SEED = 20261201
FLAGS = ["-O3", "-std=c11", "-fno-fast-math", "-ffp-contract=off", "-fno-lto"]
DRIVER_FLAGS = [*FLAGS, "-fno-tree-vectorize", "-fno-tree-slp-vectorize"]
TASKS = {"energy": ["W"], "gradient": ["W1", "W2"],
         "gradient_hessian": ["W1", "W2", "W11", "W12", "W22"]}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def linux_path(path):
    absolute = Path(path).resolve().as_posix()
    if os.name == "nt":
        return "/mnt/" + absolute[0].lower() + absolute[2:]
    return absolute


def run_native(args, *, capture=True):
    command = [str(x) for x in args]
    if os.name == "nt":
        command = ["wsl.exe", "-d", "Ubuntu-24.04", "--cd", linux_path(WORK), "--", *command]
    return subprocess.run(command, cwd=WORK, check=True, capture_output=capture,
                          text=True, encoding="utf-8")


class ScalarCPrinter(C99CodePrinter):
    """Lower every integer power identically, avoiding generic libm pow calls."""
    def _print_Pow(self, expr):
        if expr.exp.is_Integer and abs(int(expr.exp)) <= 12:
            exponent = int(expr.exp)
            if exponent == 0:
                return "1.0"
            term = "(" + self._print(expr.base) + ")"
            product = " * ".join([term] * abs(exponent))
            return "(" + product + ")" if exponent > 0 else "(1.0 / (" + product + "))"
        return super()._print_Pow(expr)


def optimized_expressions(expressions):
    """Same reciprocal sharing and canonical CSE policy for every model."""
    replacements = {I1: sp.Symbol("i1"), I2: sp.Symbol("i2")}
    lowered = [sp.N(expr, 17).xreplace(replacements) for expr in expressions]
    inverse_definitions, powers_to_inverse = [], {}
    for variable in replacements.values():
        negative_powers = {power for expr in lowered for power in expr.atoms(sp.Pow)
                           if power.base == variable and power.exp.is_Integer and power.exp < 0}
        if len(negative_powers) > 1:
            inverse = sp.Symbol(f"inv{len(inverse_definitions)}")
            inverse_definitions.append((inverse, 1 / variable))
            powers_to_inverse.update({power: inverse**(-power.exp) for power in negative_powers})
    lowered = [expr.xreplace(powers_to_inverse) for expr in lowered]
    substitutions, reduced = sp.cse(lowered, symbols=sp.numbered_symbols("t"),
                                     optimizations="basic", order="canonical")
    return inverse_definitions + substitutions, reduced


def load_models():
    record = json.loads(SOURCE.read_text(encoding="utf-8"))
    candidates = [("unpruned", "Unpruned (5 terms)", record["baseline"]["raw"]["expression"], None)]
    candidates += [(f"tau_{round(run['tolerance']*100):02d}",
                    f"{100*run['tolerance']:g}% ({run['final']['term_count']} terms)",
                    run["final"]["expression"], run["tolerance"]) for run in record["runs"]]
    models, aliases = [], {}
    for key, label, expression, tolerance in candidates:
        expr = sp.expand(sp.sympify(expression, locals={"I1": I1, "I2": I2}, rational=True))
        expr -= expr.subs({I1: 3, I2: 3})
        existing = next((m for m in models if sp.expand(m["expr"]-expr) == 0), None)
        if existing:
            aliases[key] = existing["key"]
            existing["labels"].append(label)
            continue
        models.append(dict(key=key, labels=[label], expr=expr,
                           tolerance=tolerance,
                           term_count=len([t for t in sp.Add.make_args(expr) if t.has(I1, I2)])))
        aliases[key] = key
    return models, aliases


def sample_inputs(n):
    """Equal numbers of physically admissible UT, PS and ET path states."""
    with DATA.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    rng = np.random.default_rng(SEED)
    samples, ranges = [], {}
    for index, mode in enumerate(("UT", "PS", "ET")):
        values = [float(r["stretch"]) for r in rows if r["mode"] == mode]
        lo, hi = min(values), max(values)
        size = n//3 + (index < n%3)
        stretch = rng.uniform(lo, hi, size)
        stretch[:2] = [lo, hi]
        transverse = stretch**-.5 if mode == "UT" else np.ones_like(stretch) if mode == "PS" else stretch
        third = 1/(stretch*transverse)
        i1 = stretch*stretch + transverse*transverse + third*third
        i2 = (stretch*transverse)**2 + (transverse*third)**2 + (third*stretch)**2
        samples.append(np.column_stack((i1, i2)))
        ranges[mode] = dict(stretch=[lo, hi], points=size)
    result = np.concatenate(samples)[rng.permutation(n)].astype("<f8")
    result.tofile(WORK / "inputs.bin")
    return result, dict(seed=SEED, points=n, dtype="float64", order="fixed random shuffle",
                       sampling="Uniform principal stretch within each measured loading-path range, equal mode counts; exact incompressible invariants recomputed in float64.",
                       paths=ranges, I1_range=[float(result[:,0].min()), float(result[:,0].max())],
                       I2_range=[float(result[:,1].min()), float(result[:,1].max())],
                       sha256=digest(WORK / "inputs.bin"))


def make_kernels(models):
    printer = ScalarCPrinter()
    code = ["#include <math.h>", ""]
    kernels = []
    for model in models:
        energy = model["expr"]
        gradient = [sp.diff(energy, var) for var in (I1, I2)]
        hessian = [sp.diff(energy, I1, 2), sp.diff(energy, I1, I2), sp.diff(energy, I2, 2)]
        for task, expressions in (("energy", [energy]), ("gradient", gradient),
                                  ("gradient_hessian", gradient + hessian)):
            function = model["key"] + "_" + task
            temporary, reduced = optimized_expressions(expressions)
            code.append(f"__attribute__((noinline)) void {function}(double i1, double i2, double *out) {{")
            for symbol, expr in temporary:
                code.append(f"  const double {symbol} = {printer.doprint(expr)};")
            for i, expr in enumerate(reduced):
                code.append(f"  out[{i}] = {printer.doprint(expr)};")
            code.extend(["}", ""])
            kernels.append(dict(function=function, model=model["key"], task=task,
                                outputs=TASKS[task], expressions=expressions,
                                operation_counts=dict(before_cse=int(sum(sp.count_ops(e) for e in expressions)),
                                                      after_cse=int(sum(sp.count_ops(e) for _,e in temporary)+sum(sp.count_ops(e) for e in reduced)),
                                                      temporaries=len(temporary))))
    (WORK / "kernels.c").write_text("\n".join(code), encoding="ascii")
    return kernels


DRIVER = r'''
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <sched.h>
#include <string.h>
#include <math.h>
@DECLARATIONS@
typedef void (*kernel_t)(double,double,double*);
static kernel_t functions[] = {@FUNCTIONS@};
static const char *names[] = {@NAMES@};
static const int dimensions[] = {@DIMENSIONS@};
static const int nkernels = @COUNT@;
static volatile double sink;
static uint64_t random_state=20261201;
static uint64_t next_random(void) { random_state^=random_state<<13; random_state^=random_state>>7; random_state^=random_state<<17; return random_state; }
static double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW,&t); return t.tv_sec+1.e-9*t.tv_nsec; }
static double evaluate(int k, const double *inputs, size_t n, int loops) {
  double sums[5]={0}, out[5];
  double start=seconds();
  for(int r=0;r<loops;r++) for(size_t i=0;i<n;i++) {
    functions[k](inputs[2*i],inputs[2*i+1],out);
    for(int j=0;j<dimensions[k];j++) sums[j]+=out[j];
  }
  double elapsed=seconds()-start;
  sink=sums[0]+sums[1]+sums[2]+sums[3]+sums[4];
  return elapsed;
}
int main(int argc,char**argv) {
  if(argc!=5) return 2;
  size_t n=strtoull(argv[1],NULL,10); int rounds=atoi(argv[2]); double target=atof(argv[3]);
  cpu_set_t allowed, chosen; CPU_ZERO(&allowed); int selected=-1;
  if(sched_getaffinity(0,sizeof(allowed),&allowed)==0) {
    for(int c=0;c<CPU_SETSIZE;c++) if(CPU_ISSET(c,&allowed)){selected=c;break;}
    CPU_ZERO(&chosen); CPU_SET(selected,&chosen);
    if(sched_setaffinity(0,sizeof(chosen),&chosen)!=0) return 3;
  } else return 4;
  printf("pinned_logical_cpu,%d\n",selected);
  FILE*input=fopen("inputs.bin","rb"); if(!input) return 5;
  double*values=malloc(2*n*sizeof(double)); if(!values) return 6;
  if(fread(values,sizeof(double),2*n,input)!=2*n) return 7; fclose(input);
  FILE*validation=fopen("validation.bin","wb"); if(!validation) return 8;
  for(int k=0;k<nkernels;k++) for(size_t i=0;i<n;i++) {
    double out[5]={0}; functions[k](values[2*i],values[2*i+1],out);
    for(int j=0;j<dimensions[k];j++) if(!isfinite(out[j])) return 9;
    fwrite(out,sizeof(double),dimensions[k],validation);
  }
  fclose(validation);
  if(strcmp(argv[4],"validate")==0) {free(values);return 0;}
  int loops[@COUNT@],order[@COUNT@];
  for(int k=0;k<nkernels;k++) {
    evaluate(k,values,n,4);
    int count=1; double t=evaluate(k,values,n,count);
    while(t<0.012) {count*=2;t=evaluate(k,values,n,count);}
    loops[k]=(int)ceil(target*count/t); if(loops[k]<1) loops[k]=1;
  }
  FILE*csv=fopen("timing_trials.csv","w"); if(!csv) return 10;
  fprintf(csv,"round,order,kernel,loops,points,seconds,ns_per_evaluation,checksum\n");
  for(int r=0;r<rounds;r++) {
    for(int k=0;k<nkernels;k++) order[k]=k;
    for(int k=nkernels-1;k>0;k--){int j=next_random()%(k+1);int t=order[k];order[k]=order[j];order[j]=t;}
    for(int p=0;p<nkernels;p++) {
      int k=order[p]; double t=evaluate(k,values,n,loops[k]);
      fprintf(csv,"%d,%d,%s,%d,%zu,%.17g,%.17g,%.17g\n",r+1,p+1,names[k],loops[k],n,t,t*1.e9/(n*loops[k]),sink);
    }
    fflush(csv);
    printf("completed_round,%d\n",r+1);fflush(stdout);
  }
  fclose(csv);free(values);return 0;
}
'''


def make_driver(kernels):
    substitutions = {
        "DECLARATIONS": "\n".join(f"void {k['function']}(double,double,double*);" for k in kernels),
        "FUNCTIONS": ",".join(k["function"] for k in kernels),
        "NAMES": ",".join('"'+k["function"]+'"' for k in kernels),
        "DIMENSIONS": ",".join(str(len(k["outputs"])) for k in kernels),
        "COUNT": str(len(kernels)),
    }
    source = DRIVER
    for name, value in substitutions.items():
        source = source.replace("@"+name+"@", value)
    (WORK / "driver.c").write_text(source, encoding="ascii")


def validate(kernels, inputs):
    compiled = np.fromfile(WORK / "validation.bin", dtype="<f8")
    cursor, checks = 0, []
    n = len(inputs)
    for kernel in kernels:
        size = n*len(kernel["outputs"])
        actual = compiled[cursor:cursor+size].reshape(n,-1)
        cursor += size
        columns = []
        for expr in kernel["expressions"]:
            values = sp.lambdify((I1,I2),expr,"numpy")(inputs[:,0],inputs[:,1])
            columns.append(np.broadcast_to(values,(n,)))
        expected = np.column_stack(columns)
        np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-13)
        high_precision_error = 0.
        for index in np.linspace(0,n-1,17,dtype=int):
            substitution = {I1:sp.Rational(float(inputs[index,0])), I2:sp.Rational(float(inputs[index,1]))}
            precise = np.array([float(expr.evalf(40,subs=substitution)) for expr in kernel["expressions"]])
            np.testing.assert_allclose(actual[index],precise,rtol=2e-12,atol=2e-13)
            high_precision_error=max(high_precision_error,float(np.abs(actual[index]-precise).max()))
        checks.append(dict(kernel=kernel["function"],points=n,
                           max_abs_error_numpy=float(np.max(np.abs(actual-expected))),
                           high_precision_points=17,max_abs_error_40_digit=high_precision_error))
    assert cursor == len(compiled)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points",type=int,default=32768)
    parser.add_argument("--rounds",type=int,default=15)
    parser.add_argument("--seconds-per-trial",type=float,default=.08)
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    models, aliases = load_models()
    inputs, input_info = sample_inputs(args.points)
    kernels = make_kernels(models)
    make_driver(kernels)
    commands = [["gcc",*FLAGS,"-c","kernels.c","-o","kernels.o"],
                ["gcc",*DRIVER_FLAGS,"-c","driver.c","-o","driver.o"],
                ["gcc",*FLAGS,"driver.o","kernels.o","-lm","-o","benchmark"]]
    for command in commands:
        run_native(command)
    assembly = run_native(["objdump","-d","-Mintel","benchmark"]).stdout
    (WORK/"benchmark_disassembly.txt").write_text(assembly,encoding="utf-8")
    timed_assembly = assembly.split("<evaluate>:",1)[1].split("\n\n",1)[0]
    assert not re.search(r"\b(?:addpd|mulpd|divpd|movupd|movups)\b",timed_assembly), \
        "Checksum driver unexpectedly contains packed output loads or arithmetic."
    compiler = run_native(["gcc","--version"]).stdout.splitlines()[0]
    hardware = json.loads(run_native(["lscpu","--json"]).stdout)
    execution = run_native(["./benchmark",str(args.points),str(args.rounds),str(args.seconds_per_trial),
                            "validate" if args.prepare_only else "time"])
    (WORK/"benchmark_stdout.txt").write_text(execution.stdout,encoding="utf-8")
    print(execution.stdout,flush=True)
    checks = validate(kernels,inputs)
    result = dict(
        description="Compiled scalar Polymer-gel energy and derivative evaluation costs; identical expanded-energy/CSE pipeline for all models.",
        scope={"tasks":TASKS,"includes":"Per-point scalar function call, invariant reads, all requested outputs, and independent-channel checksum accumulations.",
               "excludes":"Input/invariant construction, differentiation, CSE, compilation, fitting, finite-element kinematics, pressure, stress assembly, tangent assembly, and solver overhead.",
               "precision":"float64", "threads":1,
               "warning":"Derivative-kernel timings are not finite-element wall times or complete stress/tangent timings. Term counts alone do not predict the measured speedup."},
        method={"energy_form":"Reference-shifted, algebraically expanded additive energy for every model, including the unpruned candidate.",
                "optimization":"SymPy differentiation; shared negative integer power reciprocals; canonical CSE with basic optimizations; explicit multiplication for integer powers.",
                "timing":"CLOCK_MONOTONIC_RAW, pinned to first available logical CPU; separate translation units, no LTO, noinline scalar kernels; same fixed shuffled input for every model.",
                "checksum_control":"Only the driver disables loop and SLP vectorization. This keeps checksum reads scalar and avoids a mixed-width store-forwarding penalty when vectorized checksum loads cross separately stored scalar outputs. Kernel optimization is identical across all models and retains GCC -O3 vectorization.",
                "warmup":"Four full passes per kernel, then doubling calibration until at least 12 ms.",
                "repetitions":args.rounds,"target_seconds_per_trial":args.seconds_per_trial,
                "trial_order":"Deterministic independently shuffled kernel order each round; seed 20261201.",
                "operation_count_note":"SymPy arithmetic-operation counts after reciprocal sharing/CSE, before integer-power lowering; not machine instruction counts."},
        environment={"compiler":compiler,"compiler_argv":commands,"cpu":hardware,
                     "kernel":run_native(["uname","-a"]).stdout.strip(),
                     "host_python":sys.version,"host_platform":platform.platform(),
                     "numpy":np.__version__,"sympy":sp.__version__,
                     "pinned_logical_cpu":int(execution.stdout.splitlines()[0].split(",")[1])},
        inputs=input_info,
        aliases=aliases,
        models=[dict(key=m["key"],labels=m["labels"],term_count=m["term_count"],tolerance=m["tolerance"],expression=str(m["expr"])) for m in models],
        kernels=[{k:v for k,v in kernel.items() if k!="expressions"} for kernel in kernels],
        validation=checks,
        assembly_audit={"timed_function":"evaluate", "scalar_output_reads_verified":True,
                        "packed_output_loads_and_arithmetic_absent":True,
                        "disassembly":(WORK/"benchmark_disassembly.txt").relative_to(ROOT).as_posix()},
        sources={str(p.relative_to(ROOT)).replace("\\","/"):digest(p) for p in
                 (SOURCE,DATA,Path(__file__).resolve(),WORK/"kernels.c",WORK/"driver.c",WORK/"inputs.bin",WORK/"benchmark",WORK/"benchmark_disassembly.txt")},
    )
    if args.prepare_only:
        write_json(WORK/"preparation.json",result)
        print("Preparation and all compiled numerical checks passed.")
        return
    with (WORK/"timing_trials.csv").open(newline="") as stream:
        trials=list(csv.DictReader(stream))
    summaries={}
    for kernel in kernels:
        sample=np.array([float(row["ns_per_evaluation"]) for row in trials if row["kernel"]==kernel["function"]])
        assert len(sample)==args.rounds and np.all(sample>0)
        q1,median,q3=np.quantile(sample,[.25,.5,.75])
        summaries[kernel["function"]]=dict(model=kernel["model"],task=kernel["task"],
                                         median_ns=float(median),q1_ns=float(q1),q3_ns=float(q3),
                                         min_ns=float(sample.min()),max_ns=float(sample.max()),
                                         raw_ns=sample.tolist())
    for summary in summaries.values():
        baseline=summaries["unpruned_"+summary["task"]]["median_ns"]
        summary["speedup_vs_unpruned"]=baseline/summary["median_ns"]
    result["summary"]=summaries
    result["raw_timing_file"]=(WORK/"timing_trials.csv").relative_to(ROOT).as_posix()
    result["sources"][result["raw_timing_file"]]=digest(WORK/"timing_trials.csv")
    write_json(OUTPUT,result)
    print(json.dumps(summaries,indent=2))
    print("Saved",OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
