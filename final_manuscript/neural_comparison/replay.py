"""Observe material trials and effective Newton matrices in the failed increment."""
import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
from common import ENV_THREADS, MATERIAL, BIN, WORK, verify_kernel
from support.capture import insert_once, build

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=os.environ.get("CCX_CORE"),
                        help="CalculiX 2.23 src directory (or set CCX_CORE)")
    args = parser.parse_args()
    if not args.core:
        parser.error("provide --core or set CCX_CORE")
    verify_kernel()
    source = WORK / "NN8"
    replay = WORK / "diagnostic_replay"
    replay.mkdir()
    meta = json.loads((source / "execution.json").read_text())
    assert not meta["completed"]
    inc = meta["accepted_increments"] + 1
    dt = .0009
    # Output all material evaluations at the target time only, including the predictor.
    umat = (MATERIAL / "umat_user.f90").read_text()
    umat = insert_once(umat, "  integer :: model,ierr\n",
                             "  integer :: model,ierr\n  integer, save :: trace_unit=0\n")
    umat = insert_once(umat, "  if(ierr/=0) then\n", f"""  if (abs(time-{inc*dt:.12f}d0)<1d-8) then
    if(trace_unit==0) open(newunit=trace_unit,file='umat_trials.txt',status='replace')
    write(trace_unit,'(4(i0,1x),10(es25.16e3,1x))') &
        iel,iint,icmd,ierr,time,ttime,dtime,elconloc(2),emec
  end if
  if(ierr/=0) then
""")
    (replay / "umat_user.f90").write_text(umat)
    for name in ("invariant_models.o", "invariant_models.mod", "material_kernel.o", "material_kernel.mod"):
        shutil.copyfile(BIN / "ccx_trace_objects" / name, replay / name)
    subprocess.run(["gfortran","-O3","-fopenmp","-ffree-line-length-none","-fallow-argument-mismatch",
                    "-c","umat_user.f90"], cwd=replay, check=True)
    binary = build(replay, args.core.resolve(), inc)
    for name in ("mesh.inp","job.inp"):
        shutil.copyfile(source / name, replay / name)
    with (replay / "stdout.log").open("w") as log:
        out = subprocess.run([binary,"-i","job"], cwd=replay, env=dict(os.environ, **ENV_THREADS),
                             stdout=log, stderr=subprocess.STDOUT)
    assert out.returncode==meta["returncode"]
    for name in ("job.sta","job.cvg","job.dat"):
        assert (replay / name).read_bytes() == (source / name).read_bytes(), name
    print("Replay solver histories reproduced byte for byte", flush=True)

if __name__ == "__main__":
    main()
