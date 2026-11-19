"""Reproduce the nine balanced NN/generated-SR Engine timings on Linux."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import mpmath as mp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src/openradioss'))
sys.path.insert(0,str(ROOT/'scripts'))
from sympy_codegen import generate_model
from run_fe_suite import timers
from mlp_codegen import fortran

ORDERS=(('NN8','NN4x2','SR'),('NN4x2','SR','NN8'),('SR','NN8','NN4x2'))


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def independent_check(library,model=None):
    lib=ctypes.CDLL(str(library),mode=os.RTLD_LAZY)
    fn=lib.eval_cann_derivatives_ if model else lib.sr_gradient_
    fn.restype=None;fn.argtypes=[ctypes.POINTER(ctypes.c_double)]*4
    mp.mp.dps=60
    def energy(x,y):
        if model is None:
            return mp.mpf('.01679225654297866')*(x*x-9)-mp.mpf('1.1407400035997406')*(x/y**3-mp.mpf(1)/9)
        values=[x,y]
        for layer in model['layers'][:-1]:
            values=[sum(mp.mpf(str(w))*v for w,v in zip(row,values))+mp.mpf(str(b))
                    for row,b in zip(layer['weight'],layer['bias'])]
            values=[v if v>20 else mp.log(1+mp.exp(v)) for v in values]
        return sum(mp.mpf(str(w))*v for w,v in zip(model['layers'][-1]['weight'][0],values))
    worst=scaled=0.
    for k in range(128):
        x,y=3+17*k/127,3+37*((73*k)%128)/127
        args=[ctypes.c_double(v) for v in (x,y,0,0)]
        fn(*(ctypes.byref(v) for v in args))
        target=[float(mp.diff(energy,(mp.mpf(x),mp.mpf(y)),order)) for order in ((1,0),(0,1))]
        delta=max(abs(v.value-r) for v,r in zip(args[2:],target));worst=max(worst,delta)
        error=delta/max(1.,max(abs(v) for v in target));scaled=max(scaled,error)
        if error>=3e-12:raise ValueError(f'Independent gradient check failed: {delta}, scaled {error}')
    return {'states':128,'precision_digits':60,'maximum_absolute_gradient_error':worst,
            'maximum_scaled_gradient_error':scaled,'scaled_tolerance':3e-12}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver',type=Path,default=os.environ.get('OPENRADIOSS_ROOT'))
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.solver is None:parser.error('Set OPENRADIOSS_ROOT or --solver')
    work=args.work.resolve();solver=args.solver.resolve()
    if work.exists() and any(work.iterdir()):parser.error('Use an empty work directory')
    work.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENRADIOSS_ROOT=str(solver),OMP_NUM_THREADS='8',OMP_STACKSIZE='400m',
             OMP_PROC_BIND='true',OMP_PLACES='cores',RAD_CFG_PATH=str(solver/'hm_cfg_files'))
    env['LD_LIBRARY_PATH']=str(solver/'extlib/hm_reader/linux64')+':'+env.get('LD_LIBRARY_PATH','')
    base=work/'generated'
    config=json.loads((HERE.parent/'perforated_specimen/models/two_term.json').read_text())
    generate_model(config,base,openradioss=True)
    full=(base/'luser01.f90').read_text()
    callback=full[:re.search(r'(?m)^(?:pure\s+|recursive\s+)?subroutine sr_gradient\(',full).start()]
    anchor='call sr_gradient(i1bar, i2bar, w1, w2)'
    models={m:json.loads((HERE/f'{m}.json').read_text()) for m in ('NN8','NN4x2')}
    sources={m:callback.replace(anchor,'call eval_cann_derivatives(i1bar, i2bar, w1, w2)')+fortran(c)
             for m,c in models.items()};sources['SR']=full
    libraries={};audit={}
    for model,source in sources.items():
        folder=work/f'build_{model}';folder.mkdir()
        (folder/'luser01.f90').write_text(source)
        for name in ('lecmuser01.f90','build.sh'):shutil.copy2(base/name,folder)
        with (folder/'build.log').open('w') as stream:
            subprocess.run(['bash','build.sh'],cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        libraries[model]=folder/'libraduser_sympy.so'
        audit[model]={'source_sha256':sha(folder/'luser01.f90'),'library_sha256':sha(libraries[model]),
                      'independent_gradient_check':independent_check(libraries[model],models.get(model))}
    initial=work/'initial';initial.mkdir()
    inputs=HERE.parent/'perforated_specimen/inputs/coarse'
    shutil.copy2(inputs/'CASE_0000.rad',initial)
    shutil.copy2(base/'material.flat',initial/'material.meta')
    with (initial/'starter_stdout.log').open('w') as stream:
        subprocess.run([str(solver/'exec/starter_linux64_gf'),'-dylib',str(libraries['SR']),'-i','CASE_0000.rad'],
                       cwd=initial,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    restart=initial/'CASE_0000_0001.rst'
    if not restart.is_file():raise RuntimeError('Missing fresh generated Starter restart')
    deck=(inputs/'CASE_0001.rad').read_text()
    deck,n=re.subn(r'(/RUN/[^\n]+\n)\s*[.\dEe+\-]+',r'\g<1>2.000000000000e-02',deck)
    assert n==1 and '/DTIX' not in deck
    deck+='\n/DTIX\n1.0000000000000000e-07 1.0000000000000000e-07\n'
    audit['common_restart_sha256']=sha(restart)
    (work/'preparation_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    if args.prepare_only:
        print('Three libraries, independent gradients and fresh Starter restart verified');return
    results=[]
    for trial,order in enumerate(ORDERS,1):
        for position,model in enumerate(order,1):
            folder=work/f'trial{trial}_{model}';folder.mkdir()
            shutil.copy2(restart,folder)
            (folder/'CASE_0001.rad').write_text(deck)
            with (folder/'engine_stdout.log').open('w') as stream:
                subprocess.run(['taskset','-c','0-7',str(solver/'exec/engine_linux64_gf'),'-dylib',str(libraries[model]),
                                '-i','CASE_0001.rad'],cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            text=(folder/'CASE_0001.out').read_text()
            if 'NORMAL TERMINATION' not in text or re.search(r'NEGATIVE VOLUME|SMALL STRAIN OPTION|\bNaN\b',text):
                raise RuntimeError('Rejected solver result')
            record=dict(timers(folder),trial=trial,position=position,model=model)
            if record['cycles']!=200002:raise RuntimeError('Unequal or incomplete step workload')
            rows=re.findall(r'^\s*(\d+)\s+[.\dEe+\-]+\s+([.\dEe+\-]+)\s+\S+\s+\d+\s+[.\d+\-]+%.*$',text,re.M)
            if not rows or any(abs(float(dt)-1e-7)>1e-12 for cycle,dt in rows if int(cycle)>0):
                raise RuntimeError('A sampled step differs from 100 ns')
            results.append(record)
            (folder/'execution.json').write_text(json.dumps(record,indent=2)+'\n')
    summary={}
    for metric in ('element_wall_s','element_cpu_user_s','engine_wall_s','engine_resol_cpu_user_s'):
        s={}
        for model in ('NN8','NN4x2','SR'):
            values=[r[metric] for r in results if r['model']==model]
            s[model]={'median':statistics.median(values),'min':min(values),'max':max(values),'values':values}
        s['SR_time_reduction_percent']={m:100*(1-s['SR']['median']/s[m]['median']) for m in ('NN8','NN4x2')}
        summary[metric]=s
    (work/'results.json').write_text(json.dumps({'runs':results,'summary':summary,'audit':audit},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
