"""Audit completed scaled two-piece impacts and produce SI response figures.

Global histories avoid the converter's six undocumented columns between
global and part outputs. Frame checks retain signed determinants and split
the two materials using VTK PART_ID, not element ordering assumptions.
"""
from pathlib import Path
import argparse,csv,io,json,shutil,subprocess,tempfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'figs/golf_ball_lsdyna'
CONVERTER=None

def vtk(name,k):
    dest=HERE/f'{name}_frame{k:03d}.vtk'
    source=HERE/f'{name}A{k:03d}'
    if not dest.exists() or source.stat().st_mtime_ns>dest.stat().st_mtime_ns:
        # The converter writes many tiny lines. Render on Linux's filesystem
        # first, then copy in large blocks to the Windows workspace.
        with tempfile.TemporaryDirectory(prefix='golf-frame-') as temp:
            local=Path(temp)/'frame.vtk'
            with local.open('w') as f:subprocess.run([CONVERTER,str(source)],cwd=HERE,stdout=f,check=True)
            shutil.copyfile(local,dest)
    tok=dest.read_text().split()
    i=tok.index('TIME');time=float(tok[i+4])
    i=tok.index('POINTS');n=int(tok[i+1]);pts=np.array(tok[i+3:i+3+3*n],float).reshape(-1,3)
    i=tok.index('CELLS');nc=int(tok[i+1]);pos=i+3;cells=[]
    for _ in range(nc):
        size=int(tok[pos]);cells.append(tuple(map(int,tok[pos+1:pos+1+size])));pos+=size+1
    i=tok.index('CELL_TYPES');ct=np.array(tok[i+2:i+2+nc],int)
    def scalar(key,count):
        j=tok.index(key)+5
        return np.array(tok[j:j+count],float)
    nodeid=scalar('NODE_ID',n).astype(int)
    parts=scalar('PART_ID',nc).astype(int)
    vm=scalar('3DELEM_Von_Mises',nc)
    keep=ct==10
    return time,pts,np.array([c for c,t in zip(cells,ct) if t==10]),parts[keep],vm[keep],nodeid

def history(name):
    log=(HERE/f'{name}_engine.log').read_text(errors='replace')
    if 'NORMAL TERMINATION' not in log or any(x in log for x in ('NEGATIVE VOLUME','SMALL STRAIN OPTION','NaN')):raise ValueError(f'{name}: rejected Engine log')
    d=np.loadtxt(HERE/f'{name}T01.csv',delimiter=',',skiprows=1)
    if not np.isfinite(d).all():raise ValueError(f'{name}: non-finite histories')
    meta=json.loads((HERE/f'{name}_metadata.json').read_text())
    # A normally terminated run may stop between two history output times.
    history_interval=float(np.median(np.diff(d[:,0])))
    if d[-1,0]<meta['stop_s']-1.1*history_interval:raise ValueError(f'{name}: incomplete time')
    t=d[:,0];m=d[0,6];pz=d[:,5];py=d[:,4]
    momentum_force=np.gradient(pz,t)
    # TH/INTER stores accumulated normal/tangential impulses in this build.
    # Locate the vector by header, allowing the converter's extra columns.
    with (HERE/f'{name}T01.csv').open() as f:header=next(csv.reader(f))
    extra=d.shape[1]-len(header)
    start=next(i for i,s in enumerate(header) if 'Ball_plate_contact' in s)+extra
    impulse=-d[:,start:start+3]
    force=np.gradient(impulse[:,2],t)
    active=np.flatnonzero(force>max(.01,.001*force.max()))
    if len(active)==0:raise ValueError('No contact found')
    E0=d[0,2];energy=d[:,1]+d[:,2];stored=d[:,13]
    # Read final velocity after the primary contact; report all later motion.
    end=int(active[-1]);vfinal=float(np.mean(pz[max(end+1,len(t)*4//5):]/m)) if end<len(t)-2 else float(pz[-1]/m)
    h=dict(t=t,force=force,velocity=pz/m/1000,strain_energy=d[:,1]/1000,kinetic_energy=d[:,2]/1000,contact_elastic=stored/1000,energy_drift=100*((energy+stored)/E0-1))
    metrics=dict(initial_energy_J=float(E0/1000),mass_g=float(m*1e6),peak_force_N=float(force.max()),contact_start_ms=float(t[active[0]]*1000),contact_end_ms=float(t[active[-1]]*1000),contact_duration_ms=float((t[active[-1]]-t[active[0]])*1000),force_threshold_N=float(max(.01,.001*force.max())),rebound_normal_speed_m_s=vfinal/1000,restitution=-vfinal/(pz[0]/m),peak_strain_energy_J=float(d[:,1].max()/1000),max_abs_IE_KE_energy_drift_percent=float(np.max(abs(100*(energy/E0-1)))),max_abs_energy_with_elastic_contact_drift_percent=float(np.max(abs(h['energy_drift']))),final_energy_drift_percent=float(h['energy_drift'][-1]),normal_momentum_change_N_s=float(pz[-1]-pz[0]),final_tangential_speed_m_s=float(py[-1]/m/1000),max_normal_force_balance_error_percent=float(100*np.max(abs(force-momentum_force))/force.max()),max_normal_impulse_momentum_error_percent=float(100*np.max(abs(impulse[:,2]-(pz-pz[0])))/abs(pz[-1]-pz[0])),engine_rejected=False)
    cm_energy=np.sum(d[-1,3:6]**2)/(2*m)
    metrics['final_center_of_mass_kinetic_energy_J']=float(cm_energy/1000)
    metrics['final_nontranslational_energy_J']=float((energy[-1]-cm_energy)/1000)
    return h,metrics

def audit(name,label,frame_indices=None):
    geo=np.load(HERE/f'geometry_{label}.npz');ref=geo['points'].copy();ref[:,2]+=.15-ref[:,2].min()
    initial=ref[geo['cells']]
    initialvol=np.abs(np.linalg.det(np.transpose(initial[:,1:]-initial[:,:1],(0,2,1)))).sum()/6
    results=[]
    frames=sorted(HERE.glob(f'{name}A[0-9][0-9][0-9]'))
    selected=frames[::2] if frame_indices is None else [f for f in frames if int(f.name[-3:]) in frame_indices]
    for file in selected:
        k=int(file.name[-3:]);time,p,c,part,vm,ids=vtk(name,k)
        lookup=np.full((int(ids.max())+1,3),np.nan);lookup[1:len(ref)+1]=ref
        X=lookup[ids];xc=X[c];xx=p[c]
        DX=np.transpose(xc[:,1:]-xc[:,:1],(0,2,1));dx=np.transpose(xx[:,1:]-xx[:,:1],(0,2,1))
        F=dx@np.linalg.inv(DX);J=np.linalg.det(F)
        if (J<=0).any():raise ValueError(f'{name}: signed J <= 0')
        stretch=np.linalg.svd(F,compute_uv=False)/J[:,None]**(1/3)
        I1=(stretch**2).sum(axis=1)
        I2=(stretch[:,0]*stretch[:,1])**2+(stretch[:,0]*stretch[:,2])**2+(stretch[:,1]*stretch[:,2])**2
        bp=p[(ids>=1)&(ids<=len(ref))]
        row=dict(time_ms=time*1000,min_J=float(J.min()),max_J=float(J.max()),volume_change_percent=float(100*(np.abs(np.linalg.det(dx)).sum()/6/initialvol-1)),diameter_normal_mm=float(np.ptp(bp[:,2])))
        # Closest signed normal distance to the analytical grooved face.
        grooves=np.arange(-28,28.01,3.5)
        dist=np.min(abs(bp[:,1,None]-grooves),axis=1)
        plate_z=-.4*np.maximum(0,1-dist/.4)
        row['max_geometric_penetration_mm']=float(max(0,np.max(plate_z-bp[:,2])))
        for region,title in [(1,'core'),(2,'cover')]:
            mask=part==region
            row[title]=dict(min_isochoric_stretch=float(stretch[mask].min()),max_isochoric_stretch=float(stretch[mask].max()),max_I1=float(I1[mask].max()),max_I2=float(I2[mask].max()),peak_von_Mises_MPa=float(vm[mask].max()))
        results.append(row)
    return results

def section(points,cells,values):
    # x=0 cut, displaying transverse y and normal z so grooves are visible.
    polys=[];colors=[]
    tolerance=1e-9  # mm; retain vertices lying on the cutting plane.
    for cell,value in zip(cells,values):
        p=points[cell]
        if p[:,0].min()>tolerance or p[:,0].max()<-tolerance:continue
        crosses=[v[1:].copy() for v in p if abs(v[0])<=tolerance]
        for a,b in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)):
            # On-plane vertices were already added. Only interpolate an
            # edge whose endpoints lie strictly on opposite sides.
            if not ((p[a,0]<-tolerance and p[b,0]>tolerance) or
                    (p[b,0]<-tolerance and p[a,0]>tolerance)):continue
            f=-p[a,0]/(p[b,0]-p[a,0])
            crosses.append((p[a]+f*(p[b]-p[a]))[1:])
        unique=[]
        for v in crosses:
            if not any(np.linalg.norm(v-u)<=tolerance for u in unique):unique.append(v)
        if len(unique)>=3:
            q=np.array(unique);mid=q.mean(axis=0)
            order=np.argsort(np.arctan2(q[:,1]-mid[1],q[:,0]-mid[0]));q=q[order]
            area=abs(np.dot(q[:,0],np.roll(q[:,1],1))-np.dot(q[:,1],np.roll(q[:,0],1)))/2
            if area>tolerance*tolerance:polys.append(q);colors.append(value)
    return polys,np.array(colors)

def draw_histories(axes,hist,labels=('coarse','fine')):
    """Plot the three physical responses shared by SI S19 and main Fig. 2E."""
    for label in labels:
        style={'coarse':'--','fine':'-'}.get(label,':')
        for model,col in [('AB','#24639a'),('SR','#c85a36')]:
            h=hist[f'{model}_{label.upper()}_SCALED']
            for ax,y in zip(axes,[h['force']/1000,h['velocity'],h['strain_energy']]):
                ax.plot(h['t']*1000,y,style,color=col,lw=1.1,label=f'{model}, {label}')


def plot_histories(hist,labels=('coarse','fine')):
    with plt.rc_context({'font.family':'serif','font.size':9,'pdf.fonttype':42}):
        fig,axes=plt.subplots(1,3,figsize=(10,3.0),layout='constrained')
        draw_histories(axes,hist,labels)
        for ax,lab in zip(axes,['Normal force (kN)','Normal velocity (m/s)','Strain energy (J)']):
            ax.set(xlabel='Time (ms)',ylabel=lab,xlim=(0,1));ax.grid(alpha=.2)
        axes[0].legend(fontsize=6.5,frameon=False,ncol=2)
        fig.savefig(OUT/'histories.pdf');fig.savefig(OUT/'histories.png',dpi=220);plt.close(fig)


def side_view_rotation(angle_deg):
    """In-plane rotation shared with the three-dimensional surface view.

    The saved coordinates place the plate in the x-y plane and the initial
    velocity at ``angle_deg`` to that plane. Rotating the y-z projection by
    ``90 - angle_deg`` shows horizontal incidence and an inclined plate.
    The rotation equals the y-z block of the matrix used by
    ``render_surface_sequence.py``; the x=0 cut plane is left unchanged.
    """
    beta=np.deg2rad(90-angle_deg)
    return np.array([[np.sin(beta),-np.cos(beta)],
                     [np.cos(beta),np.sin(beta)]])


def select_sequence_frames(hist,metrics,label='fine'):
    """Return common AB-timed animation frames for both sequence figures."""
    ab=f'AB_{label.upper()}_SCALED'
    h=hist[ab];peak=h['t'][np.argmax(h['strain_energy'])];end=metrics[ab]['contact_end_ms']/1000
    frames=sorted(HERE.glob(f'{ab}A[0-9][0-9][0-9]'))
    meta=json.loads((HERE/f'{ab}_metadata.json').read_text())
    ts=np.array([(int(p.name[-3:])-1)*meta['stop_s']/40 for p in frames])
    return [int(frames[np.argmin(abs(ts-t))].name[-3:])
            for t in [0,peak*.5,peak,end,min(.001,end+.00015)]]


def plot_sequence(hist,metrics,labels=('coarse','fine')):
    """Compare mesh/model sections at common times and spatial limits."""
    reference=labels[-1]
    chosen=select_sequence_frames(hist,metrics,reference)
    meta=json.loads((HERE/f'AB_{reference.upper()}_SCALED_metadata.json').read_text())
    rows=[(label,model) for label in labels for model in ('AB','SR')]
    data={(label,model):[vtk(f'{model}_{label.upper()}_SCALED',k) for k in chosen]
          for label,model in rows}
    times=[values[0] for values in data[reference,'AB']]
    # Fixed 0-25 MPa colour scale; stresses above 25 MPa saturate at the
    # top colour instead of setting the upper bound from the peak value.
    norm=Normalize(0,25)
    rot=side_view_rotation(float(meta['angle_deg_from_plate']))
    panels={};lo=np.full(2,np.inf);hi=-lo
    for key,values in data.items():
        panels[key]=[]
        for t,p,c,part,vm,ids in values:
            polys,vals=section(p,c,vm)
            polys=[poly@rot.T for poly in polys]
            panels[key].append((t,polys,vals))
            for poly in polys:
                lo=np.minimum(lo,poly.min(axis=0));hi=np.maximum(hi,poly.max(axis=0))
    yy=np.linspace(-27,27,5401)
    dist=np.min(abs(yy[:,None]-np.arange(-28,28.01,3.5)),axis=1)
    zz=-.4*np.maximum(0,1-dist/.4)
    profile=np.column_stack((yy,zz))@rot.T
    lo=np.minimum(lo,profile.min(axis=0));hi=np.maximum(hi,profile.max(axis=0))
    pad=.02*(hi-lo);lo-=pad;hi+=pad
    fig,axes=plt.subplots(len(rows),len(chosen),figsize=(10.6,2.1*len(rows)+.3),
                          layout='constrained',squeeze=False)
    for i,(label,model) in enumerate(rows):
        for j,(ax,(t,polys,vals)) in enumerate(zip(axes[i],panels[label,model])):
            # The plate is drawn first so the opaque ball section occludes
            # its trace, as in the three-dimensional surface sequence.
            ax.plot(profile[:,0],profile[:,1],color='black',lw=.7,zorder=1)
            # Avoid antialiasing seams between adjacent section polygons;
            # rasterize the field only so PDF viewers cannot add hairlines.
            coll=PolyCollection(polys,array=vals,cmap='viridis',norm=norm,
                                edgecolors='none',linewidths=0,
                                antialiaseds=False,rasterized=True,zorder=2)
            ax.add_collection(coll)
            ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal')
            ax.axis('off')
            if i==0:
                time_text=f'{times[j]*1000:.4f}'
                if time_text.endswith('.0000'):time_text=time_text[:-5]
                ax.set_title(f'{time_text} ms',fontsize=11)
        axes[i,0].text(-.06,.5,f'{label.title()}\n{model}',
                       transform=axes[i,0].transAxes,ha='right',va='center',fontsize=11)
    colorbar=fig.colorbar(coll,ax=axes.ravel().tolist(),ticks=np.arange(0,26,5),
                          orientation='horizontal',location='bottom',
                          shrink=.34,aspect=35,fraction=.025,pad=.035)
    colorbar.set_label('von Mises stress (MPa)',fontsize=11)
    colorbar.ax.tick_params(labelsize=10)
    # Export the complete section panel through Agg at 600 dpi. The hybrid
    # PDF rasterizer can drop coincident initial cut facets even when the
    # Agg preview is correct. An opaque RGB image keeps both formats equal.
    from PIL import Image
    buffer=io.BytesIO()
    fig.savefig(buffer,format='png',dpi=600,facecolor='white')
    buffer.seek(0)
    raster=np.asarray(Image.open(buffer).convert('RGB'))
    pdf_fig=plt.figure(figsize=fig.get_size_inches())
    pdf_ax=pdf_fig.add_axes([0,0,1,1])
    pdf_ax.imshow(raster,interpolation='none',aspect='auto');pdf_ax.axis('off')
    pdf_fig.savefig(OUT/'sequence.pdf',dpi=600)
    plt.close(pdf_fig);buffer.close()
    fig.savefig(OUT/'sequence.png',dpi=180);plt.close(fig)


def main(labels,figures_only=False):
    OUT.mkdir(exist_ok=True);hist={};metrics=json.loads((HERE/'impact_metrics.json').read_text()) if figures_only else {}
    for label in labels:
        for model in ('AB','SR'):
            name=f'{model}_{label.upper()}_SCALED'
            hist[name],m=history(name)
            if figures_only:continue
            m['frames']=audit(name,label)
            m['initial_axial_diameter_mm']=m['frames'][0]['diameter_normal_mm']
            m['max_axial_compression_mm']=m['initial_axial_diameter_mm']-min(f['diameter_normal_mm'] for f in m['frames'])
            m['max_penetration_mm']=max(f['max_geometric_penetration_mm'] for f in m['frames'])
            metrics[name]=m
    keys=['peak_force_N','contact_duration_ms','max_axial_compression_mm','rebound_normal_speed_m_s','restitution']
    metrics['relative_SR_minus_AB_percent']={label:{k:100*(metrics[f'SR_{label.upper()}_SCALED'][k]/metrics[f'AB_{label.upper()}_SCALED'][k]-1) for k in keys} for label in labels}
    (HERE/'impact_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42})
    plot_histories(hist,labels)
    plot_sequence(hist,metrics,labels)
    print(json.dumps({k:{p:v for p,v in m.items() if p!='frames'} for k,m in metrics.items()},indent=2))

