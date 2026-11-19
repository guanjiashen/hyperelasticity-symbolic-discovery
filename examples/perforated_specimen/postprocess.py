"""Extract four generated-code runs, including gap-safe 20 N comparisons."""
from pathlib import Path
import argparse
import gzip
import json
import shutil
import subprocess
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'postprocessing'))
import extract as e
import case_view
import plot_fields as p

def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def convert(case,mesh,solver):
    for filename in (e.MESHES[mesh],'mesh_metadata.json','zhan_fig11_experiment.csv'):
        if not (case/filename).exists():shutil.copy2(HERE/'inputs'/mesh/filename,case/filename)
    if (case/'selected_state.json').exists() and (case/'converted_frames.json').exists():
        frames=json.loads((case/'converted_frames.json').read_text())
        for item in frames.values():
            path=case/item['vtk']
            if not path.exists() and path.with_suffix('.vtk.gz').exists():
                with gzip.open(path.with_suffix('.vtk.gz'),'rb') as a,path.open('wb') as b:shutil.copyfileobj(a,b)
        if all((case/item['vtk']).is_file() for item in frames.values()):return
    if solver is None:raise ValueError('Set --solver to convert raw animations')
    subprocess.run([sys.executable,str(HERE/'postprocessing/select_state.py'),e.NAME+'T01.csv'],
                   cwd=case,capture_output=True,text=True,check=True)
    state=json.loads((case/'selected_state.json').read_text());index=state['selected_animation_index']
    frames={}
    for k in range(max(1,index-1),min(73,index+2)):
        target=case/('selected_state.vtk' if k==index else f'neighbor_A{k:03d}.vtk')
        with target.open('w') as stream:
            subprocess.run([str(solver/'exec/anim_to_vtk_linux64_gf'),str(case/f'{e.NAME}A{k:03d}')],
                           stdout=stream,check=True)
        frames[str(k)]={'animation':f'{e.NAME}A{k:03d}','vtk':target.name,'time_s':(k-1)*.0025}
    save(case/'converted_frames.json',frames)

def jacobians(data):
    result = []
    for cell in data['cells']:
        ids = list(dict.fromkeys(cell))
        if len(ids) not in (4,6): continue
        X, x = data['reference'][ids], data['points'][ids]
        F = np.linalg.lstsq(X-X.mean(axis=0),x-x.mean(axis=0),rcond=None)[0].T
        result.append(float(np.linalg.det(F)))
    assert result and np.isfinite(result).all() and min(result)>0
    return {'cells':len(result),'minimum_J':min(result),'maximum_J':max(result)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=HERE/'results')
    parser.add_argument('--solver',type=Path)
    parser.add_argument('--figures',type=Path,default=HERE/'figs')
    parser.add_argument('--name',default='CASE',help='CASE for reproduced runs; FIG10_CANN_CSR for archived logs')
    args=parser.parse_args();args.runs=args.runs.resolve();e.NAME=args.name
    args.figures.mkdir(parents=True,exist_ok=True)
    results={};fields={};estimates={}
    for model in ('two_term','five_term'):
        e.HERE=args.runs/model;results[model]={};fields[model]={};estimates[model]={}
        for mesh in ('coarse','fine'):
            convert(e.HERE/mesh,mesh,args.solver)
            report,data,estimated,path20,history=e.case_results(mesh)
            report['saved_state_jacobians']=jacobians(data)
            results[model][mesh]=report;fields[model][mesh]=data;estimates[model][mesh]=estimated
    common=np.logical_and.reduce([np.isfinite(d['experiment_prediction']) for cases in fields.values() for d in cases.values()])
    common20=common & np.logical_and.reduce([np.isfinite(d) for cases in estimates.values() for d in cases.values()])
    for model in results:
        for mesh in results[model]:
            results[model][mesh]['experiment_errors']=e.h.errors(fields[model][mesh]['experiment_prediction'],e.TARGET,e.POSITIONS,common)
            results[model][mesh]['force_20N_experiment_errors']=e.h.errors(estimates[model][mesh],e.TARGET,e.POSITIONS,common20)
    comparison=e.compare_paths(fields['two_term']['coarse']['s'],fields['two_term']['coarse']['path'],fields['two_term']['fine']['path'])
    p.HERE=args.runs/'two_term';p.OUT=args.figures;p.ORIGINAL=p.HERE/'coarse'
    cases={m:case_view.load_case(p.HERE/m,e.MESHES[m]) for m in e.MESHES}
    p.validation_panel(cases['coarse']);scale=p.field_panel(cases['coarse'])
    p.si_path_panel(cases);stress=p.si_stress_panel()
    save(args.runs/'prediction_summary.json',{'implementation':'SymPy-generated fixed energy gradients','cases':results,
         'common_experimental_points':int(common.sum()),'common_20N_points':int(common20.sum()),
         'two_term_mesh_comparison':comparison,'von_mises':stress,'field_scale':scale})
    print('Extracted four complete runs and rendered field/path figures')

if __name__=='__main__':main()
