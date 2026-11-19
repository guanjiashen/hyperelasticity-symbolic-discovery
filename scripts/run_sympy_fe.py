"""Run a published FE case with freshly generated SymPy material code (Linux)."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/openradioss'))
from sympy_codegen import generate_model
from sympy_bundle import generate_bundle


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def run(case,model,mesh,work,solver,threads=4,cpus=None,stop=None):
    source=ROOT/'examples'/case
    allowed={'perforated_specimen':('two_term','five_term'),'golf_ball_impact':('AB','SR')}
    if model not in allowed[case]:raise ValueError(f'{case}: choose {allowed[case]}')
    work=Path(work).resolve()
    if work.exists() and any(work.iterdir()):raise ValueError('Use an empty work directory for a fresh Starter restart')
    work.mkdir(parents=True,exist_ok=True)
    generated=work/'generated'
    for asset in (source/'inputs'/mesh).iterdir():
        if asset.is_file() and asset.suffix != '.rad':
            shutil.copy2(asset,work/asset.name)
    config=json.loads((source/'models'/f'{model}.json').read_text())
    if case=='golf_ball_impact':
        metadata=generate_bundle(config,generated)
        for layer in ('core','cover'):shutil.copy2(generated/'models'/layer/'material.flat',work/f'{layer}.meta')
    else:
        metadata=generate_model(config,generated,openradioss=True)
        shutil.copy2(generated/'material.flat',work/'material.meta')
    env=dict(os.environ,OPENRADIOSS_ROOT=str(solver),OMP_NUM_THREADS=str(threads),
             OMP_STACKSIZE='400m',OMP_PROC_BIND='true',OMP_PLACES='cores',RAD_CFG_PATH=str(solver/'hm_cfg_files'))
    env['LD_LIBRARY_PATH']=str(solver/'extlib/hm_reader/linux64')+':'+env.get('LD_LIBRARY_PATH','')
    with (work/'build.log').open('w') as log:
        subprocess.run(['bash','build.sh'],cwd=generated,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for suffix in ('0000','0001'):
        text=(source/'inputs'/mesh/f'CASE_{suffix}.rad').read_text()
        if suffix=='0001' and stop is not None:
            text,count=re.subn(r'(/RUN/[^\n]+\n)\s*[.\dEe+\-]+',rf'\g<1>{stop:.16e}',text)
            assert count==1
        (work/f'CASE_{suffix}.rad').write_text(text)
    library=generated/'libraduser_sympy.so'
    report={'case':case,'model':model,'mesh':mesh,'threads':threads,'cpus':cpus,
            'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'library_sha256':digest(library),'solver_sha256':digest(solver/'exec/engine_linux64_gf'),
            'metadata':metadata,'normal_termination':False}
    prefix=['taskset','-c',cpus] if cpus else []
    try:
        for phase,suffix in (('starter','0000'),('engine','0001')):
            command=prefix+[str(solver/'exec'/f'{phase}_linux64_gf'),'-dylib',str(library),'-i',f'CASE_{suffix}.rad']
            report[phase+'_command']=command
            start=time.monotonic()
            with (work/f'{phase}_stdout.log').open('w') as log:
                subprocess.run(command,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            report[phase+'_elapsed_s']=time.monotonic()-start
            if phase=='starter' and not (work/'CASE_0000_0001.rst').exists():raise RuntimeError('No fresh Starter restart')
        log=(work/'CASE_0001.out').read_text(errors='replace')
        if 'NORMAL TERMINATION' not in log or re.search(r'NEGATIVE VOLUME|SMALL STRAIN OPTION|\bNaN\b',log):
            raise RuntimeError('Rejected Engine result')
        report['normal_termination']=True
        with (work/'history_conversion.log').open('w') as log:
            subprocess.run([str(solver/'exec/th_to_csv_linux64_gf'),'CASET01','CASET01'],cwd=work,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        report['input_sha256']={p.name:digest(p) for p in work.glob('*.rad')}
        report['history_sha256']=digest(work/'CASET01.csv')
    finally:
        (work/'execution.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['perforated_specimen','golf_ball_impact'],required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--mesh',choices=['coarse','fine'],required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--solver',type=Path,default=os.environ.get('OPENRADIOSS_ROOT'))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--cpus',help='Optional Linux taskset CPU list')
    parser.add_argument('--stop',type=float,help='Override only for an implementation smoke check')
    args=parser.parse_args()
    if args.solver is None:parser.error('Set OPENRADIOSS_ROOT or --solver')
    result=run(args.case,args.model,args.mesh,args.work,args.solver.resolve(),args.threads,args.cpus,args.stop)
    print(json.dumps({'normal_termination':result['normal_termination'],'work':str(args.work)},indent=2))


if __name__=='__main__':main()
