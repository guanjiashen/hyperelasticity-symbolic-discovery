"""Replay the two local Newton tests with the exported plate material."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUBLIC = ROOT / "release/github-checkout"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    material = PUBLIC / "src/calculix"
    solver = work / "ccx_mapping"
    subprocess.run([sys.executable, material / "link_native.py", "--sources",
                    work / "generated/invariant_models.f90", work / "plate/material_kernel.f90",
                    material / "umat_user.f90", "--core-dir", args.core.resolve(), "--output",
                    solver, "--instrumentation", "newton_mapping"], check=True)
    newton = work / "newton"
    subprocess.run([sys.executable, PUBLIC / "examples/calculix_perforated/newton.py",
                    "--solver", solver, "--work", newton, "--workers", "4"], check=True)
    coarse = work / "plate/coarse/accepted_states.bin"
    history_sha = digest(newton / "unperturbed/accepted_states.bin")
    if history_sha != digest(coarse):
        raise ValueError("Production and Newton diagnostic state histories differ.")
    shutil.copyfile(newton / "newton_summary.json", HERE / "newton_summary.json")
    record = {"coarse_accepted_states_sha256": history_sha, "mapping_binary_sha256": digest(solver),
              "trace_sha256": {p.parent.name: digest(p) for p in sorted(newton.glob("*/newton_trace.csv"))}}
    (HERE / "newton_provenance.json").write_text(json.dumps(record, indent=2) + "\n")
