"""Run the full generated-code mesh/model suite, with serial paired golf timing."""
from pathlib import Path
import argparse
import json
import os
import re
import statistics
from run_sympy_fe import run


def timers(folder):
    text=(folder/'CASE_0001.out').read_text()
    result={'cycles':int(re.search(r'TOTAL NUMBER OF CYCLES\s*:\s*(\d+)',text)[1]),
            'engine_wall_s':float(re.search(r'ENGINE RUNTIME\s*=\s*([.\dEe+\-]+)',text)[1])}
    for title,kind in (('ELAPSED TIME','wall'),('CPU USER TIME','cpu_user')):
        block=text.split(f'** {title} **',1)[1]
        row=re.search(r'^\s*#PROC\s+([^\n]+)\n\s*1\s+([^\n]+)',block,re.M)
        if row is None:raise ValueError(f'Missing {title} phase table')
        columns=row[1].split();values=list(map(float,row[2].split()))
        if len(columns)!=len(values):raise ValueError(f'Malformed {title} phase table')
        phases=dict(zip(columns,values))
        if not {'ELEMENT','RESOL'} <= phases.keys():raise ValueError(f'Missing phases in {title}')
        result[f'element_{kind}_s']=phases['ELEMENT']
        result[f'engine_resol_{kind}_s']=phases['RESOL']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['perforated_specimen','golf_ball_impact'],required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--solver',type=Path,default=os.environ.get('OPENRADIOSS_ROOT'))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--cpus',help='Linux CPU affinity list, e.g. 0-3')
    args=parser.parse_args()
    if args.solver is None:parser.error('Set OPENRADIOSS_ROOT or --solver')
    results=[]
    for mesh in ('coarse','fine'):
        if args.case=='perforated_specimen':
            jobs=[(1,m) for m in ('two_term','five_term')]
        else:
            jobs=[(i,m) for i,order in enumerate((('AB','SR'),('SR','AB'),('AB','SR')),1) for m in order]
        for trial,model in jobs:
            folder=args.work/(f'{model}/{mesh}' if args.case=='perforated_specimen' else f'{mesh}/trial{trial}_{model}')
            report=run(args.case,model,mesh,folder,args.solver.resolve(),args.threads,args.cpus)
            record=dict(timers(folder),model=model,mesh=mesh,trial=trial,normal_termination=report['normal_termination'])
            if args.case=='golf_ball_impact' and record['cycles']!=40002:raise RuntimeError('Unexpected golf cycle count')
            results.append(record)
            (args.work/'partial_results.json').write_text(json.dumps(results,indent=2)+'\n')
    summary={}
    if args.case=='golf_ball_impact':
        for mesh in ('coarse','fine'):
            summary[mesh]={}
            for metric in ('engine_wall_s','element_wall_s','element_cpu_user_s'):
                s={}
                for model in ('AB','SR'):
                    vals=[r[metric] for r in results if r['mesh']==mesh and r['model']==model]
                    s[model]={'median':statistics.median(vals),'min':min(vals),'max':max(vals),'values':vals}
                s['SR_time_reduction_percent']=100*(1-s['SR']['median']/s['AB']['median'])
                summary[mesh][metric]=s
    (args.work/'results.json').write_text(json.dumps({'runs':results,'summary':summary},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
