"""Generate the primary PySR law and run the four manuscript plate cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT / "release/github-checkout"
MATERIAL = PUBLIC / "src/calculix"
EXAMPLE = PUBLIC / "examples/calculix_perforated"
SELECTION = HERE.parent / "pysr_rational_silicone_20261215/original_seed_42/selection.json"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expression():
    selected = json.loads(SELECTION.read_text())["raw_expression"]
    cg = load_module("sympy_codegen", PUBLIC / "src/openradioss/sympy_codegen.py")
    raw = cg.parse_expression(selected)
    x, y = cg.I1, cg.I2
    psi = raw - raw.subs({x: 3, y: 3})
    return cg, x, y, psi


def generate(work):
    cg, x, y, psi = expression()
    generated = work / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    derivatives = [psi, psi.diff(x), psi.diff(y), psi.diff(x, 2), psi.diff(x, y), psi.diff(y, 2)]
    outputs = ["w", "w1", "w2", "w11", "w12", "w22"]
    code = (MATERIAL / "invariant_models.f90").read_text()
    for name, number in (("sr_combined", 6), ("sr_first", 3)):
        routine, _ = cg._fortran_routine(name, outputs[:number], derivatives[:number])
        code, count = re.subn(rf"(?ms)^pure subroutine {name}\(.*?^end subroutine {name}$",
                              lambda match: routine.rstrip(), code)
        if count != 1:
            raise ValueError(f"Expected exactly one template routine named {name}")
    target = generated / "invariant_models.f90"
    target.write_text(code)
    records = {"source": str(SELECTION.relative_to(ROOT)), "selection_sha256": digest(SELECTION),
               "energy": str(psi), "bulk_energy": "K*(J-1-log(J))", "K_MPa": 36.3943223324938,
               "invariant_models_sha256": digest(target)}
    (generated / "generation.json").write_text(json.dumps(records, indent=2) + "\n")
    for path in (generated / "generation.json", target):
        dest = HERE / "generated"
        dest.mkdir(exist_ok=True)
        shutil.copyfile(path, dest / path.name)


def link(work, core):
    plate = work / "plate"
    plate.mkdir(parents=True, exist_ok=True)
    volume = load_module("volumetric_model", ROOT / "r3_checks/volumetric_specimen/run.py")
    kernel = plate / "material_kernel.f90"
    kernel.write_text(volume.change_kernel((MATERIAL / kernel.name).read_text(), "miehe"))
    subprocess.run([sys.executable, MATERIAL / "link_native.py", "--core-dir", core,
                    "--sources", work / "generated/invariant_models.f90", kernel, MATERIAL / "umat_user.f90",
                    "--instrumentation", "accepted_states", "--output", plate / "ccx_trace"], check=True)


def solve(plate, case):
    example = load_module("public_runner", EXAMPLE / "run.py")
    solver = plate / "ccx_trace"
    if case != "slower":
        deck = "coarse_half_dt" if case == "half_step" else case
        example.run_case(solver, deck, plate / case, 2400, states=True)
        return
    folder = plate / case
    folder.mkdir()
    shutil.copyfile(EXAMPLE / "inputs/coarse/mesh.inp", folder / "mesh.inp")
    original = (EXAMPLE / "inputs/coarse/job.inp").read_text()
    prefix, data = original.split("*AMPLITUDE,NAME=GRIP_DISPLACEMENT\n")
    amplitude, step = data.split("*STEP,")
    rows = [row.split(",") for row in amplitude.strip().splitlines()]
    assert len(rows) == 203 and step.count("0.0009,0.18") == 1
    scaled = "".join(f"{2*float(t):.12e},{u}\n" for t, u in rows)
    (folder / "job.inp").write_text(prefix + "*AMPLITUDE,NAME=GRIP_DISPLACEMENT\n" + scaled
                                   + "*STEP," + step.replace("0.0009,0.18", "0.0018,0.36"))
    env = dict(os.environ, CCX_DYNAMIC_STATE="accepted_states.bin")
    env.update(dict.fromkeys(example.THREAD_VARIABLES, "1"))
    with (folder / "stdout.log").open("w") as log:
        subprocess.run([solver, "-i", "job"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    assert "Job finished" in (folder / "stdout.log").read_text()
    final = (folder / "job.sta").read_text().splitlines()[-1].split()
    assert int(final[1]) == 200 and float(final[5]) == .36


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    generate(work)
    link(work, args.core.resolve())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda case: solve(work / "plate", case), ("coarse", "fine", "half_step", "slower")))
