"""Run the two frozen neural laws with the R11.2-verified logarithmic bulk law."""
import argparse
import json
import os
import shutil
import subprocess

import numpy as np
from common import ENV_THREADS, EXAMPLE, HERE, NEURAL_DECK, PUBLIC, BIN, WORK, module, verify_kernel

def execute(model):
    verify_kernel()
    run = WORK / model
    run.mkdir(parents=True)
    for name in ("mesh.inp", "job.inp"):
        shutil.copyfile(NEURAL_DECK / f"radioss_coarse_{model}_n200" / name, run / name)
    assert (run / "mesh.inp").read_bytes() == (BIN / "coarse/mesh.inp").read_bytes()
    env = dict(os.environ, **ENV_THREADS, CCX_DYNAMIC_STATE="accepted_states.bin")
    with (run / "stdout.log").open("w") as log:
        out = subprocess.run([BIN / "ccx_trace", "-i", "job"], cwd=run, env=env,
                             stdout=log, stderr=subprocess.STDOUT)
    rows = [line.split() for line in (run / "job.sta").read_text().splitlines()[2:] if line.strip()]
    accepted = [r for r in rows if len(r)==7 and "U" not in r[2]]
    completed = "Job finished" in (run / "stdout.log").read_text() and out.returncode==0
    summary = {"model": model, "logarithmic_bulk_MPa": 36.3943223324938,
               "returncode": out.returncode, "completed": completed, "accepted_increments": len(accepted),
               "last_time_s": float(accepted[-1][5]), "newton_updates_all": sum(int(r[3]) for r in rows)}
    (run / "execution.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)

def analyze(model):
    run = WORK / model
    post = module("wedge_post", EXAMPLE / "postprocess.py")
    post.DYNAMIC.ROOT = PUBLIC
    old = post.DYNAMIC.constitutive
    # Keep the default logarithmic volumetric term.  For the neural models the
    # default constitutive routine already uses this R11.2-verified response.
    post.DYNAMIC.constitutive = old
    report = post.analyze_run(run, EXAMPLE / "inputs/coarse", model, run / "analysis",
                              run / "accepted_states.bin", 20.)
    dest = HERE / "fe" / model
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("history.csv", "summary.json", "path.csv", "experimental_points.csv"):
        source = run / "analysis" / name
        if source.exists():
            shutil.copyfile(source, dest / name)
    for name in ("job.sta", "job.cvg", "execution.json"):
        shutil.copyfile(run / name, dest / name)
    print(model, report["metrics"], flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("NN8","NN4x2"))
    parser.add_argument("--post-only", action="store_true")
    args = parser.parse_args()
    if not args.post_only:
        execute(args.model)
    analyze(args.model)
