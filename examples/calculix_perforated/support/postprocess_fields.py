"""Direct C3D20 displacement-gradient sampling from CalculiX ASCII FRD.

Only writes analysis_fields/. Does not modify inputs, solver outputs or papers.
Printed strain E is deliberately not used to recover F.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent
OUT=HERE/'analysis_fields'
EXPERIMENT=HERE.parents[1]/'perforated_specimen/inputs/coarse/zhan_fig11_experiment.csv'
LOCAL=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1],
                [0,-1,-1],[1,0,-1],[0,1,-1],[-1,0,-1],
                [0,-1,1],[1,0,1],[0,1,1],[-1,0,1],
                [-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def write_csv(path,headers,rows):
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(headers);writer.writerows(rows)


def shape_and_derivatives(q):
    """Standard serendipity C3D20 interpolation in Abaqus/CalculiX order."""
    q=np.asarray(q,float)
    N=np.empty(20);dN=np.empty((20,3))
    for a,p in enumerate(LOCAL):
        factors=1+q*p
        zero=np.flatnonzero(p==0)
        if not len(zero):
            D=np.dot(q,p)-2
            N[a]=np.prod(factors)*D/8
            for k in range(3):
                dN[a,k]=p[k]*np.prod(np.delete(factors,k))*(D+factors[k])/8
        else:
            k=int(zero[0]);other=[j for j in range(3) if j!=k]
            N[a]=(1-q[k]**2)*np.prod(factors[other])/4
            dN[a,k]=-q[k]*np.prod(factors[other])/2
            for j in other:
                rest=other[1] if j==other[0] else other[0]
                dN[a,j]=(1-q[k]**2)*p[j]*factors[rest]/4
    return N,dN


def read_frd(path):
    """Read fixed-width ASCII coordinates and DISP blocks, ignoring stress/E."""
    coordinates={};frames=[];mode=None;values={};time=None;increment=None;step=None
    with Path(path).open(encoding='ascii',errors='strict') as stream:
        for line in stream:
            if line.startswith('    2C'):
                mode='coordinates';continue
            if line.startswith('    1PSTEP'):
                fields=line.split();increment=int(fields[-2]);step=int(fields[-1]);continue
            if line.startswith('  100C'):
                fields=line.split();time=float(fields[2].replace('D','E'));continue
            if line.startswith(' -4'):
                name=line[5:13].strip()
                mode='displacement' if name=='DISP' else None
                values={};continue
            if line.startswith(' -3'):
                if mode=='displacement':
                    if time is None or not values:raise ValueError('Incomplete FRD DISP block')
                    ids=np.array(sorted(values),int)
                    frames.append({'frame_index':len(frames)+1,'time':time,'increment':increment,'step':step,
                                   'node_ids':ids,'u':np.array([values[int(i)] for i in ids])})
                mode=None;continue
            if line.startswith(' -1') and mode in ('coordinates','displacement'):
                node=int(line[3:13])
                vector=[float(line[13+12*k:25+12*k].replace('D','E')) for k in range(3)]
                if mode=='coordinates':coordinates[node]=vector
                else:values[node]=vector
    if not coordinates or not frames:raise ValueError('No ASCII FRD coordinates/DISP blocks')
    return coordinates,frames


def load_mesh(directory):
    path=Path(directory)
    if path.is_dir():path=path/'mesh_arrays.npz'
    with np.load(path) as data:
        ids=np.asarray(data['node_ids'],int);X=np.asarray(data['coordinates'],float)
        eid=np.asarray(data['element_ids'],int);conn=np.asarray(data['connectivity'],int)
    lookup={int(n):i for i,n in enumerate(ids)}
    indices=np.asarray([[lookup[int(n)] for n in row] for row in conn],int)
    return {'path':path,'node_ids':ids,'X':X,'element_ids':eid,'indices':indices,'Xe':X[indices]}


def align_displacements(mesh,coordinates,frame):
    lookup={int(n):i for i,n in enumerate(frame['node_ids'])}
    missing=[int(n) for n in mesh['node_ids'] if int(n) not in lookup]
    if missing:raise ValueError(f'FRD lacks {len(missing)} mesh nodes')
    U=frame['u'][[lookup[int(n)] for n in mesh['node_ids']]]
    frdX=np.asarray([coordinates[int(n)] for n in mesh['node_ids']])
    discrepancy=float(np.max(abs(frdX-mesh['X'])))
    if discrepancy>1e-4:raise ValueError(f'FRD/reference coordinates disagree by {discrepancy} mm')
    if not np.isfinite(U).all():raise ValueError('Nonfinite FRD displacement')
    return U,discrepancy


def reference_path():
    slope=.0233;intercept=-22.95
    left_x=(-62-intercept/165)/(1+slope/165)
    start=np.array([0.,intercept,1.75])
    end=np.array([left_x,slope*left_x+intercept,1.75])
    return start,end


def reference_positions(s):
    start,end=reference_path();direction=(end-start)/np.linalg.norm(end-start)
    return start+np.asarray(s)[:,None]*direction


def inverse_map(Xe,target):
    """No extrapolation: a converged natural point must lie in [-1,1]^3."""
    q=np.zeros(3)
    for _ in range(25):
        N,dN=shape_and_derivatives(q);residual=N@Xe-target
        if np.linalg.norm(residual)<2e-9:break
        J=Xe.T@dN
        try:delta=np.linalg.solve(J,residual)
        except np.linalg.LinAlgError:return None
        # Guard Newton on candidate boxes near a curved hole boundary.
        norm=np.linalg.norm(delta)
        if norm>2:delta*=2/norm
        q-=delta
        if np.max(abs(q))>5:return None
    N,dN=shape_and_derivatives(q)
    residual=float(np.linalg.norm(N@Xe-target))
    if residual>2e-7 or np.max(abs(q))>1+2e-7:return None
    return q,N,dN,residual


def locate_points(mesh,points):
    Xe=mesh['Xe'];minimum=Xe.min(axis=1);maximum=Xe.max(axis=1)
    results=[]
    for point in points:
        # The small padding covers extrema of a curved quadratic edge between nodes.
        candidates=np.flatnonzero(np.all((minimum-.2<=point)&(point<=maximum+.2),axis=1))
        found=[]
        for e in candidates:
            inverse=inverse_map(Xe[e],point)
            if inverse is not None:
                q,N,dN,residual=inverse
                # At the front surface all points have t~1. Prefer the in-plane
                # interior, then the smallest element ID, at an interface tie.
                found.append((float(max(abs(q[:2]))),int(mesh['element_ids'][e]),e,q,N,dN,residual))
        if not found:results.append(None);continue
        winner=min(found,key=lambda a:(a[0],a[1]))
        _,_,e,q,N,dN,residual=winner
        results.append({'element_index':int(e),'element_id':int(mesh['element_ids'][e]),
                        'q':q,'N':N,'dN':dN,'residual_mm':residual,'containing_elements':len(found)})
    return results


def sample_field(mesh,U,points,locations=None):
    if locations is None:locations=locate_points(mesh,points)
    values=np.full(len(points),np.nan);J=np.full(len(points),np.nan)
    current=np.full((len(points),3),np.nan);Fs=np.full((len(points),3,3),np.nan)
    for i,loc in enumerate(locations):
        if loc is None:continue
        e=loc['element_index'];dN=loc['dN'];ue=U[mesh['indices'][e]]
        reference_jacobian=mesh['Xe'][e].T@dN
        F=np.eye(3)+(ue.T@dN)@np.linalg.inv(reference_jacobian)
        determinant=float(np.linalg.det(F))
        if determinant<=0:raise ValueError(f'Nonpositive deformation J at sample {i}, element {loc["element_id"]}')
        values[i]=np.linalg.svd(F,compute_uv=False)[0];J[i]=determinant;Fs[i]=F
        current[i]=loc['N']@(mesh['Xe'][e]+ue)
    return {'stretch':values,'J':J,'current':current,'F':Fs,'locations':locations}


def force_frames(frames,history_path):
    blocks=json.loads(Path(history_path).read_text())
    force=[b for b in blocks if b['kind']=='force' and b['set'].upper()=='TOP']
    if not force:raise ValueError('History JSON has no TOP force blocks')
    times=np.asarray([b['time'] for b in force]);forces=np.asarray([abs(b['data'][0][1]) for b in force])
    records=[]
    for frame in frames:
        j=int(np.argmin(abs(times-frame['time'])))
        if abs(times[j]-frame['time'])>2e-6:raise ValueError('FRD time has no matching TOP reaction record')
        records.append({'frame_index':frame['frame_index'],'time':frame['time'],'increment':frame['increment'],
                        'step':frame['step'],'force_N':float(forces[j])})
    return records


def errors(prediction,target,s):
    valid=np.isfinite(prediction);delta=prediction[valid]-target[valid]
    if not len(delta):return {'valid_points':0}
    return {'valid_points':int(valid.sum()),'rmse_stretch':float(np.sqrt(np.mean(delta**2))),
            'mae_stretch':float(np.mean(abs(delta))),'max_abs_error_stretch':float(np.max(abs(delta))),
            'signed_bias_stretch':float(np.mean(delta)), 'excluded_s_mm':s[~valid].tolist()}


def segments(mask):
    change=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(change==1),np.flatnonzero(change==-1)))


def output_field(directory,name,mesh,U,path_s,experiment_s,target,path_locations,experiment_locations):
    path_points=reference_positions(path_s);experiment_points=reference_positions(experiment_s)
    path=sample_field(mesh,U,path_points,path_locations)
    experiment=sample_field(mesh,U,experiment_points,experiment_locations)
    rows=[]
    for i,s in enumerate(path_s):
        loc=path_locations[i]
        rows.append([s,*path_points[i],path['stretch'][i],path['J'][i],*path['current'][i],
                     loc['element_id'] if loc else '',loc['residual_mm'] if loc else ''])
    write_csv(directory/f'{name}_path.csv',['s_mm','reference_x_mm','reference_y_mm','reference_z_mm',
              'maximum_principal_stretch_3d','J','current_x_mm','current_y_mm','current_z_mm','element_id','inverse_residual_mm'],rows)
    write_csv(directory/f'{name}_experiment_points.csv',
              ['s_mm','experiment_stretch','prediction_3d','covered','error','J','element_id'],
              [[s,t,p,int(np.isfinite(p)),p-t,experiment['J'][i],experiment_locations[i]['element_id'] if experiment_locations[i] else '']
               for i,(s,t,p) in enumerate(zip(experiment_s,target,experiment['stretch']))])
    valid=np.isfinite(path['stretch']);i=int(np.nanargmax(path['stretch']))
    top=abs(mesh['X'][:,1])<1e-7
    return {'errors':errors(experiment['stretch'],target,experiment_s),
            'path_peak_3d_stretch':float(path['stretch'][i]),'path_peak_s_mm':float(path_s[i]),
            'path_J_range':[float(np.nanmin(path['J'])),float(np.nanmax(path['J']))],
            'material_path_segments_mm':[[float(path_s[a]),float(path_s[b-1])] for a,b in segments(valid)],
            'top_UY_range_mm':[float(U[top,1].min()),float(U[top,1].max())]},path,experiment


def plot_case(directory,path_s,experiment_s,target,fields):
    try:import matplotlib.pyplot as plt
    except ImportError:return None
    fig,ax=plt.subplots(figsize=(8.2,3.7),layout='constrained')
    ax.scatter(experiment_s,target,s=22,facecolors='white',edgecolors='black',label='Experiment',zorder=4)
    for number,(name,(path,_)) in enumerate(fields.items()):
        for j,(a,b) in enumerate(segments(np.isfinite(path['stretch']))):
            ax.plot(path_s[a:b],path['stretch'][a:b],color=f'C{number}',lw=1.2,label=name.replace('_',' ') if j==0 else None)
    ax.set(xlabel='Reference path coordinate s (mm)',ylabel='Maximum principal stretch (3D)',xlim=(0,62))
    ax.grid(color='.88',ls='--',lw=.6);ax.legend(frameon=False,fontsize=8)
    target_path=directory/'path_fields.png';fig.savefig(target_path,dpi=200,facecolor='white');plt.close(fig)
    return str(target_path)


def run(mesh_path,frd_path,label,history_path=None,target_force=20.,requested_time=None,spacing=.05):
    if Path(label).name!=label:raise ValueError('Label must be a single directory name')
    directory=OUT/label;directory.mkdir(parents=True,exist_ok=True)
    mesh=load_mesh(mesh_path);coordinates,frames=read_frd(frd_path)
    input_mesh=mesh['path'].parent/'mesh.inp'
    execution_path=Path(frd_path).parent/'execution.json'
    executed_mesh_verified=None
    if execution_path.exists() and input_mesh.exists():
        execution=json.loads(execution_path.read_text())
        executed_mesh_verified=sha(input_mesh)==execution['mesh_sha256']
        if not executed_mesh_verified:raise ValueError('Canonical mesh.inp differs from recorded executed mesh hash')
    reactions=force_frames(frames,history_path) if history_path else None
    if requested_time is not None:
        selected=min(range(len(frames)),key=lambda i:abs(frames[i]['time']-requested_time))
    elif reactions:
        selected=min(range(len(frames)),key=lambda i:abs(reactions[i]['force_N']-target_force))
    else:selected=len(frames)-1
    U,discrepancy=align_displacements(mesh,coordinates,frames[selected])
    raw=list(csv.DictReader(EXPERIMENT.open()))
    experiment_s=np.array([float(r['path_position_mm']) for r in raw]);target=np.array([float(r['maximum_principal_stretch']) for r in raw])
    start,end=reference_path();length=float(np.linalg.norm(end-start))
    path_s=np.linspace(0,length,int(round(length/spacing))+1)
    path_locations=locate_points(mesh,reference_positions(path_s))
    experiment_locations=locate_points(mesh,reference_positions(experiment_s))
    selected_report,path,experiment=output_field(directory,'saved_closest',mesh,U,path_s,experiment_s,target,path_locations,experiment_locations)
    selected_metadata={k:frames[selected][k] for k in ('frame_index','time','increment','step')}
    if reactions:selected_metadata.update(reactions[selected])
    report={'method':'Direct C3D20 natural-coordinate inverse mapping and F=I+(dU/dxi)(dX/dxi)^-1 at reference points; largest singular value of 3D F.',
            'comparison_limit':'Original explicit postprocessing used cell-centre F followed by nodal area projection; direct C3D20 point derivatives are a different spatial extraction, so errors are not strictly equivalent.',
            'interface_rule':'Choose a containing element with the most interior in-plane natural point, then smallest element ID; no nodal projection and no extrapolation through holes.',
            'mesh':str(mesh['path']),'mesh_sha256':sha(mesh['path']),'frd':str(frd_path),'frd_sha256':sha(frd_path),
            'executed_mesh_input_sha256':sha(input_mesh) if input_mesh.exists() else None,
            'executed_mesh_matches_canonical_input':executed_mesh_verified,
            'frd_coordinate_rounding_max_mm':discrepancy,'nodes':len(mesh['node_ids']),'elements':len(mesh['element_ids']),
            'selected_saved_frame':selected_metadata,'saved_closest':selected_report,'experiment_raw_points':len(target),
            'reference_path_start_mm':start.tolist(),'reference_path_end_mm':end.tolist(),'path_spacing_mm':float(path_s[1]-path_s[0]),
            'max_inverse_residual_mm':float(max(loc['residual_mm'] for loc in path_locations if loc)),
            'printed_strain_used':False}
    fields={'saved_closest':(path,experiment)}
    if reactions:
        write_csv(directory/'frd_reaction_frames.csv',['frame_index','time','increment','step','force_N'],
                  [[r[k] for k in ('frame_index','time','increment','step','force_N')] for r in reactions])
        brackets=[(i,i+1) for i in range(len(frames)-1) if reactions[i]['force_N']<=target_force<=reactions[i+1]['force_N']]
        if brackets:
            lo,hi=min(brackets,key=lambda p:abs(frames[p[0]]['time']-frames[selected]['time']))
            lower,remainder=align_displacements(mesh,coordinates,frames[lo]);upper,_=align_displacements(mesh,coordinates,frames[hi])
            alpha=(target_force-reactions[lo]['force_N'])/(reactions[hi]['force_N']-reactions[lo]['force_N'])
            estimate=(1-alpha)*lower+alpha*upper
            estimated_report,path20,experiment20=output_field(directory,'target_force_U_estimate',mesh,estimate,path_s,experiment_s,target,path_locations,experiment_locations)
            estimated_report.update({'target_force_N':target_force,'bracketing_frames':[reactions[lo],reactions[hi]],'upper_weight':alpha,
                                     'note':'Linear interpolation of nodal U in force, followed by F/SVD evaluation; a kinematic estimate, not a saved equilibrium state.'})
            report['target_force_U_estimate']=estimated_report
            fields['target_force_U_estimate']=(path20,experiment20)
        else:report['target_force_U_estimate']={'available':False,'reason':'Saved converged fields do not bracket target force.'}
    report['plot']=plot_case(directory,path_s,experiment_s,target,fields)
    save_json(directory/'field_summary.json',report)
    print(json.dumps(report,indent=2),flush=True)
    return report


def self_check():
    """Affine kinematics on a curved quadratic element and a real FRD parser check."""
    rng=np.random.default_rng(20261120)
    X=(LOCAL+1)/2
    # Perturb midside geometry without changing node ordering; affine spatial maps
    # must still recover the exact F using the curved reference Jacobian.
    X[8:]+=rng.normal(0,.015,size=(12,3))
    expected=np.array([[1.1,.2,-.03],[.04,.9,.05],[0.,.02,1.03]])
    translation=np.array([2.,-3.,.7]);U=X@expected.T+translation-X
    largest=0.;partition=0.;derivative_error=0.;inverse_error=0.
    for q in rng.uniform(-.9,.9,size=(30,3)):
        N,dN=shape_and_derivatives(q)
        recovered=np.eye(3)+(U.T@dN)@np.linalg.inv(X.T@dN)
        largest=max(largest,float(abs(recovered-expected).max()))
        partition=max(partition,abs(N.sum()-1),float(abs(dN.sum(axis=0)).max()))
        h=1e-5
        finite=np.column_stack([(shape_and_derivatives(q+np.eye(3)[k]*h)[0]-shape_and_derivatives(q-np.eye(3)[k]*h)[0])/(2*h) for k in range(3)])
        derivative_error=max(derivative_error,float(abs(finite-dN).max()))
        inverse=inverse_map(X,N@X)
        assert inverse is not None
        inverse_error=max(inverse_error,float(abs(inverse[0]-q).max()))
    assert largest<1e-12 and partition<1e-13 and derivative_error<1e-9 and inverse_error<1e-8
    smoke=HERE/'solver_setup/smoke_c3d20r_connectivity/cube_builtin.frd'
    parser={}
    if smoke.exists():
        coords,frames=read_frd(smoke)
        f=frames[-1];u=dict(zip(f['node_ids'],f['u']))
        assert len(coords)==20 and len(frames)>=1 and abs(f['time']-1)<1e-8 and abs(u[3][1]-.2)<1e-10
        parser={'ascii_smoke_frames':len(frames),'nodes':len(coords),'last_time':f['time'],'node_3_UY_mm':float(u[3][1])}
    mesh=load_mesh(HERE/'cases/perforated_pilot')
    rows=list(csv.DictReader(EXPERIMENT.open()));s=np.array([float(r['path_position_mm']) for r in rows])
    locations=locate_points(mesh,reference_positions(s))
    data=sample_field(mesh,np.zeros_like(mesh['X']),reference_positions(s),locations)
    assert np.max(abs(data['stretch'][np.isfinite(data['stretch'])]-1))<1e-14
    result={'affine_F_max_absolute_error':largest,'partition_derivative_sum_max_error':partition,
            'analytic_shape_derivative_finite_difference_error':derivative_error,'inverse_coordinate_max_error':inverse_error,
            'FRD_parser':parser,'pilot_reference_covered_experiment_points':int(np.isfinite(data['stretch']).sum()),
            'pilot_excluded_experiment_s_mm':s[~np.isfinite(data['stretch'])].tolist(),
            'zero_displacement_stretch_exactly_one':True}
    save_json(OUT/'self_check.json',result);print(json.dumps(result,indent=2));return result


def compare(labels):
    """Compare existing target-force fields on their common reference samples."""
    records={};paths={};points={}
    for label in labels:
        directory=OUT/label
        records[label]=json.loads((directory/'field_summary.json').read_text())
        paths[label]=list(csv.DictReader((directory/'target_force_U_estimate_path.csv').open()))
        points[label]=list(csv.DictReader((directory/'target_force_U_estimate_experiment_points.csv').open()))
    first=labels[0]
    path_s=np.array([float(r['s_mm']) for r in paths[first]])
    s=np.array([float(r['s_mm']) for r in points[first]])
    target=np.array([float(r['experiment_stretch']) for r in points[first]])
    path_values={k:np.array([float(r['maximum_principal_stretch_3d']) for r in paths[k]]) for k in labels}
    point_values={k:np.array([float(r['prediction_3d']) for r in points[k]]) for k in labels}
    for label in labels:
        assert np.allclose([float(r['s_mm']) for r in paths[label]],path_s)
        assert np.allclose([float(r['s_mm']) for r in points[label]],s)
    common=np.logical_and.reduce([np.isfinite(point_values[k]) for k in labels])
    common_path=np.logical_and.reduce([np.isfinite(path_values[k]) for k in labels])
    result={'labels':labels,'force_N':records[first]['target_force_U_estimate']['target_force_N'],
            'method':records[first]['method'],'spatial_extraction_limit':records[first]['comparison_limit'],
            'equilibrium_state_limit':'All target-force fields are U interpolation estimates between saved converged fields.',
            'common_experiment_points':int(common.sum()),'cases':{}}
    for label in labels:
        prediction=point_values[label].copy();prediction[~common]=np.nan
        result['cases'][label]={'nodes':records[label]['nodes'],'elements':records[label]['elements'],
                                'metrics':errors(prediction,target,s),
                                'estimated_top_UY_mm':records[label]['target_force_U_estimate']['top_UY_range_mm'][0]}
    if len(labels)==2:
        a,b=labels;difference=path_values[b][common_path]-path_values[a][common_path]
        exp_difference=point_values[b][common]-point_values[a][common]
        result['second_minus_first']={'common_path_samples':int(common_path.sum()),
                                      'path_rms_stretch':float(np.sqrt(np.mean(difference**2))),
                                      'path_mae_stretch':float(np.mean(abs(difference))),
                                      'path_max_abs_stretch':float(np.max(abs(difference))),
                                      'experiment_point_rms_stretch':float(np.sqrt(np.mean(exp_difference**2))),
                                      'experiment_point_max_abs_stretch':float(np.max(abs(exp_difference))),
                                      'top_UY_change_mm':result['cases'][b]['estimated_top_UY_mm']-result['cases'][a]['estimated_top_UY_mm'],
                                      'rmse_change_percent':100*(result['cases'][b]['metrics']['rmse_stretch']/result['cases'][a]['metrics']['rmse_stretch']-1)}
    write_csv(OUT/'SR_mesh_comparison_points.csv',['s_mm','experiment_stretch','common_covered',*labels],
              [[x,t,int(c),*[point_values[k][i] for k in labels]] for i,(x,t,c) in enumerate(zip(s,target,common))])
    try:
        import matplotlib.pyplot as plt
        plt.rcParams['pdf.fonttype']=42
        fig,axes=plt.subplots(1,2,figsize=(11.8,3.8),layout='constrained')
        axes[0].scatter(s[common],target[common],s=23,facecolors='white',edgecolors='black',label='Experiment',zorder=4)
        for number,label in enumerate(labels):
            text=f'SR, {records[label]["elements"]} C3D20R'
            for j,(left,right) in enumerate(segments(np.isfinite(path_values[label]))):
                axes[0].plot(path_s[left:right],path_values[label][left:right],color=f'C{number}',lw=1.3,label=text if j==0 else None)
            axes[1].plot(s[common],point_values[label][common]-target[common],'o',color=f'C{number}',ms=3.5,label=text)
        axes[1].axhline(0,color='black',lw=.7)
        axes[0].set_ylabel('Maximum principal stretch (3D)')
        axes[1].set_ylabel('Prediction minus experiment')
        for ax in axes:
            ax.set_xlabel('Reference path coordinate s (mm)');ax.set_xlim(0,62)
            ax.grid(color='.88',ls='--',lw=.6);ax.legend(frameon=False,fontsize=8)
        fig.suptitle('Nodal displacement fields interpolated to 20 N; direct C3D20 gradients',fontsize=10)
        fig.savefig(OUT/'SR_mesh_path_comparison.png',dpi=240,facecolor='white')
        fig.savefig(OUT/'SR_mesh_path_comparison.pdf',facecolor='white')
        plt.close(fig)
    except ImportError:pass
    save_json(OUT/'SR_mesh_comparison.json',result)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh',type=Path);parser.add_argument('--frd',type=Path)
    parser.add_argument('--label',default='case');parser.add_argument('--history-json',type=Path)
    parser.add_argument('--target-force',type=float,default=20.);parser.add_argument('--time',type=float)
    parser.add_argument('--spacing',type=float,default=.05);parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--compare-labels',nargs='+')
    args=parser.parse_args()
    if args.self_check:self_check()
    elif args.compare_labels:compare(args.compare_labels)
    else:
        if args.mesh is None or args.frd is None:parser.error('--mesh and --frd are required')
        run(args.mesh,args.frd,args.label,args.history_json,args.target_force,args.time,args.spacing)
