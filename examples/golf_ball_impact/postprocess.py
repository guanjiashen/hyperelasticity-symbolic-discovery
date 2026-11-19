"""Extract generated-code golf histories, compression, signed J and figures."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'postprocessing'))


def link(source,target):
    if target.is_symlink():
        if target.resolve()!=source.resolve():raise ValueError(f'Alias points elsewhere: {target}')
    elif target.exists():raise ValueError(f'Existing non-alias retained: {target}')
    else:target.symlink_to(source.resolve())


def main_figures(output,history):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from render_surface_sequence import draw_surface_sequence
    from analyze import draw_histories
    import figstyle as fs
    fig=plt.figure(figsize=(7.3,2.05))
    boxes=[[(.07+c*.183,y,.178,.43) for c in range(5)] for y in [.49,.045]]
    manifest=draw_surface_sequence(fig,boxes,zoom=1.50)
    for row,model in enumerate(['AB','SR']):
        fig.text(.057,boxes[row][0][1]+.215,model,ha='right',va='center',fontsize=8,fontweight='bold')
    for c,frame in enumerate(manifest[:5]):
        fig.text(boxes[0][c][0]+.089,.975,f"{frame['time_ms']:.3f} ms",ha='center',va='top',fontsize=7)
    for suffix in ('pdf','png'):fig.savefig(output/f'fig2_ab_impact.{suffix}',dpi=600,facecolor='white')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.3,1.38))
    fig.subplots_adjust(left=.065,right=.99,bottom=.28,top=.75,wspace=.36)
    draw_histories(axes,history,labels=('fine',))
    for ax,title in zip(axes,['Normal force (kN)','Normal velocity (m/s)','Strain energy (J)']):
        ax.set(xlabel='Time (ms)',xlim=(0,1));ax.set_title(title,fontsize=8,pad=3);fs.style_axes(ax)
    fig.legend(handles=[Line2D([],[],color='#24639a',label='AB'),Line2D([],[],color='#c85a36',label='SR')],
               loc='upper center',bbox_to_anchor=(.52,1.02),ncol=2,frameon=False,fontsize=7)
    for suffix in ('pdf','png'):fig.savefig(output/f'fig2_ab_histories.{suffix}',dpi=300,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True,help='Output root from scripts/run_fe_suite.py')
    parser.add_argument('--solver',type=Path,required=True)
    parser.add_argument('--stage',type=Path,required=True,help='New analysis directory for aliases and converted frames')
    parser.add_argument('--figures',type=Path,required=True)
    args=parser.parse_args();args.runs=args.runs.resolve();args.stage=args.stage.resolve()
    args.stage.mkdir(parents=True,exist_ok=True);args.figures.mkdir(parents=True,exist_ok=True)
    import analyze
    analyze.HERE=args.stage;analyze.OUT=args.figures.resolve()
    analyze.CONVERTER=str(args.solver.resolve()/'exec/anim_to_vtk_linux64_gf')
    # Import helpers after rebinding the stage and converter.
    import compression_fields
    sources={};repeat={}
    for mesh in ('coarse','fine'):
        link(HERE/'inputs'/mesh/'geometry.npz',args.stage/f'geometry_{mesh}.npz')
        for model in ('AB','SR'):
            run=args.runs/mesh/f'trial1_{model}'
            execution=json.loads((run/'execution.json').read_text())
            assert execution['normal_termination'], run
            deck=next(run.glob('*_0000.rad'));actual=deck.name[:-9]
            alias=f'{model}_{mesh.upper()}_SCALED'
            for file in run.glob(actual+'*'):
                if file.is_file():link(file,args.stage/(alias+file.name[len(actual):]))
            link(run/'engine_stdout.log',args.stage/f'{alias}_engine.log')
            meta=json.loads((HERE/'inputs'/mesh/'geometry_metadata.json').read_text())
            meta.update(model=model,results_status='normally terminated generated-code simulation',
                        cover_status='Selected isochoric energy with the common layer multiplier; no model-specific cover refit')
            for layer in ('core','cover'):
                m=json.loads((HERE/'generated'/model/'models'/layer/'model.json').read_text())
                meta[f'{layer}_initial_shear_MPa']=m['initial_shear_modulus']
            (args.stage/f'{alias}_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
            history=run/f'{actual}T01.csv'
            sources[alias]={'run':str(run),'case':actual,'history_sha256':hashlib.sha256(history.read_bytes()).hexdigest()}
            arrays=[]
            for trial in (1,2,3):
                directory=args.runs/mesh/f'trial{trial}_{model}'
                assert json.loads((directory/'execution.json').read_text())['normal_termination'], directory
                filename=next(directory.glob('*T01.csv'))
                values=np.loadtxt(filename,delimiter=',',skiprows=1)
                assert np.isfinite(values).all(), filename
                arrays.append(values)
            assert all(a.shape==arrays[0].shape for a in arrays)
            scale=np.maximum(1.,np.max(abs(arrays[0]),axis=0))
            repeat[f'{mesh}_{model}']={'trials':3,'maximum_history_difference_scaled_by_column':
                max(float(np.max(abs(a-arrays[0])/scale)) for a in arrays[1:])}
    hist={};metrics={}
    for mesh in ('coarse','fine'):
        n=len(np.load(args.stage/f'geometry_{mesh}.npz')['points'])
        for model in ('AB','SR'):
            name=f'{model}_{mesh.upper()}_SCALED'
            hist[name],metrics[name]=analyze.history(name)
            frames=sorted(args.stage.glob(f'{name}A[0-9][0-9][0-9]'))
            diameters=[compression_fields.diameter(name,int(f.name[-3:]),n) for f in frames]
            metrics[name].update(initial_axial_diameter_mm=diameters[0],max_axial_compression_mm=diameters[0]-min(diameters),
                                 compression_field_interval_ms=.025,compression_diameter_by_frame_mm=diameters)
    chosen=analyze.select_sequence_frames(hist,metrics,'fine')
    for mesh in ('coarse','fine'):
        for model in ('AB','SR'):
            name=f'{model}_{mesh.upper()}_SCALED';metrics[name]['frames']=analyze.audit(name,mesh,chosen)
    keys=('peak_force_N','contact_duration_ms','max_axial_compression_mm','rebound_normal_speed_m_s','restitution','peak_strain_energy_J')
    metrics['relative_SR_minus_AB_percent']={mesh:{key:100*(metrics[f'SR_{mesh.upper()}_SCALED'][key]/metrics[f'AB_{mesh.upper()}_SCALED'][key]-1)
                                                for key in keys} for mesh in ('coarse','fine')}
    metrics['coarse_to_fine_percent']={model:{key:100*(metrics[f'{model}_FINE_SCALED'][key]/metrics[f'{model}_COARSE_SCALED'][key]-1)
                                            for key in keys} for model in ('AB','SR')}
    (args.stage/'impact_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    analyze.plot_histories(hist);analyze.plot_sequence(hist,metrics)
    main_figures(args.figures,hist)
    (args.stage/'publication_results.json').write_text(json.dumps({'sources':sources,'metrics':metrics,'repeat_audit':repeat},indent=2)+'\n')
    print(json.dumps({'response':metrics['relative_SR_minus_AB_percent'],'repeat_audit':repeat},indent=2))


if __name__=='__main__':main()
