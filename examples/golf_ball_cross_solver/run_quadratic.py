"""Prepare or rerun the quadratic OpenRadioss golf-ball case on Linux."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
GOLF = HERE.parent / "golf_ball_impact"
QUADRATIC = HERE / "results" / "quadratic"
FORM_TWO = re.compile(rb"(?m)^((?:core|cover)\.meta\r?\n[^\r\n]+\r?\n[ \t]*)2(?=\r?$)")


def input_decks(mesh):
    """Reconstruct the four exact inputs without duplicating the archived mesh."""
    name = f"SR_{mesh.upper()}_SCALED"
    reference = GOLF / "results" / mesh / "runs" / "trial1_SR"
    expected = json.loads((QUADRATIC / mesh / "run.json").read_text())["input_sha256"]
    files = {filename: (reference / filename).read_bytes() for filename in expected}
    starter = f"{name}_0000.rad"
    matches = FORM_TWO.findall(files[starter])
    if len(matches) != 2 or {match.splitlines()[0] for match in matches} != {b"core.meta", b"cover.meta"}:
        raise ValueError("Expected one form-2 input for each golf-ball layer")
    files[starter] = FORM_TWO.sub(rb"\g<1>1", files[starter])
    for filename, content in files.items():
        if hashlib.sha256(content).hexdigest() != expected[filename]:
            raise ValueError(f"{filename}: does not match the archived quadratic run")
    return name, files


def prepare(mesh, work):
    name, files = input_decks(mesh)
    work.mkdir(parents=True, exist_ok=False)
    for filename, content in files.items():
        (work / filename).write_bytes(content)
    source = GOLF / "generated" / "SR"
    generated = work / "generated"
    generated.mkdir()
    for filename in ("build.sh", "lecmuser01.f90", "luser01.f90"):
        shutil.copyfile(source / filename, generated / filename)
    return name


def run(name, work, solver, cpus):
    env = dict(os.environ, OPENRADIOSS_ROOT=str(solver), OMP_NUM_THREADS="4",
               OMP_STACKSIZE="400m", OMP_PROC_BIND="true", OMP_PLACES="cores",
               RAD_CFG_PATH=str(solver / "hm_cfg_files"))
    env["LD_LIBRARY_PATH"] = str(solver / "extlib/hm_reader/linux64") + ":" + env.get("LD_LIBRARY_PATH", "")
    tools = solver / "exec"
    generated = work / "generated"
    library = generated / "libraduser_sympy.so"

    def execute(command, cwd, log):
        with (work / log).open("w") as stream:
            subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    execute(["bash", "build.sh"], generated, "build.log")
    prefix = ["taskset", "-c", cpus] if cpus else []
    for phase, suffix in (("starter", "0000"), ("engine", "0001")):
        deck = f"{name}_{suffix}.rad"
        execute(prefix + [tools / f"{phase}_linux64_gf", "-dylib", library, "-i", deck],
                work, f"{phase}_stdout.log")
        if phase == "starter" and not (work / f"{name}_0000_0001.rst").is_file():
            raise RuntimeError("Starter did not produce a restart")
    log = (work / f"{name}_0001.out").read_text(errors="replace")
    if "NORMAL TERMINATION" not in log or re.search(r"NEGATIVE VOLUME|SMALL STRAIN OPTION|\bNaN\b", log):
        raise RuntimeError("Incomplete or invalid Engine result")
    history = f"{name}T01"
    execute([tools / "th_to_csv_linux64_gf", history, history], work, "history_conversion.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=("coarse", "fine"), required=True)
    parser.add_argument("--work", type=Path, required=True, help="New run directory")
    parser.add_argument("--solver", type=Path, default=os.environ.get("OPENRADIOSS_ROOT"))
    parser.add_argument("--cpus", help="Optional CPU affinity list for Linux taskset")
    parser.add_argument("--prepare-only", action="store_true", help="Check and write inputs without launching a solver")
    args = parser.parse_args()
    if args.solver is None and not args.prepare_only:
        parser.error("Set OPENRADIOSS_ROOT or specify --solver")
    work = args.work.resolve()
    name = prepare(args.mesh, work)
    if not args.prepare_only:
        run(name, work, args.solver.resolve(), args.cpus)
    print(f"{name}: quadratic IFORM=1 in both layers in {work}")


if __name__ == "__main__":
    main()
