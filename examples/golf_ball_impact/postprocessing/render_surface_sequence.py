"""Three-dimensional dimpled surfaces from accepted fine-grid nodal fields."""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from analyze import HERE,OUT,history,select_sequence_frames,vtk

def draw_surface_sequence(fig, boxes=None, zoom=1.20, view='side'):
    """Draw the saved nodal surfaces in a standalone or manuscript layout.

    With explicit boxes, the caller supplies row labels and time headings.
    The side view rigidly rotates the saved scene to show horizontal
    incidence and the inclined plate. Deformation and physical results
    are unchanged; overview retains the previous three-dimensional view.
    """
    geo=np.load(HERE/'geometry_fine.npz')
    ref=geo['points'];tri=geo['outer_triangles'];pp=geo['plate_points'];pt=geo['plate_triangles']
    r=ref[tri];rn=np.cross(r[:,1]-r[:,0],r[:,2]-r[:,0])
    orientation=np.sign(np.sum(rn*r.mean(axis=1),axis=1))
    metadata=json.loads((HERE/'AB_FINE_SCALED_metadata.json').read_text())
    angle=float(metadata['angle_deg_from_plate'])
    beta=np.deg2rad(90-angle)
    rotation=(np.array([[1,0,0],[0,np.sin(beta),-np.cos(beta)],
                        [0,np.cos(beta),np.sin(beta)]])
              if view=='side' else np.eye(3))
    light=np.array([1.,-.65,.85] if view=='side' else [-.6,-.7,1.])
    light/=np.linalg.norm(light)
    plate=pp[pt];centers=plate.mean(axis=1)
    plate=plate[(abs(centers[:,0])<28)&(abs(centers[:,1])<27)]
    plate=plate@rotation.T
    pn=np.cross(plate[:,1]-plate[:,0],plate[:,2]-plate[:,0]);pn/=np.linalg.norm(pn,axis=1)[:,None]
    pc=np.array([.57,.65,.70])[None,:]*(.55+.45*np.maximum(0,pn@light))[:,None]
    hist={f'{model}_FINE_SCALED':history(f'{model}_FINE_SCALED')[0]
          for model in ('AB','SR')}
    metrics=json.loads((HERE/'impact_metrics.json').read_text())
    frames=select_sequence_frames(hist,metrics,'fine')
    manifest=[]
    for row,model in enumerate(('AB','SR')):
        for col,k in enumerate(frames):
            t,p,c,parts,vm,ids=vtk(f'{model}_FINE_SCALED',k)
            lookup=np.full(int(ids.max())+1,-1,int);lookup[ids]=np.arange(len(ids))
            mapped=lookup[tri+1]
            if (mapped<0).any():raise ValueError('Missing outer-surface nodes')
            xyz=p[mapped]
            normal=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])*orientation[:,None]
            normal/=np.linalg.norm(normal,axis=1)[:,None]
            xyz=xyz@rotation.T
            normal=normal@rotation.T
            shade=.30+.70*np.maximum(0,normal@light)
            colors=np.array([.95,.965,.985])[None,:]*shade[:,None]
            if boxes is None:
                ax=fig.add_subplot(2,5,row*5+col+1,projection='3d',computed_zorder=False)
            else:
                ax=fig.add_axes(boxes[row][col],projection='3d',computed_zorder=False)
            # Sort all opaque faces together so near surfaces occlude far ones.
            # Disabling per-face antialiasing prevents subpixel transparent
            # seams between adjacent ball facets from revealing the plate.
            faces=np.concatenate((plate,xyz))
            rgb=np.concatenate((pc,colors))
            rgba=np.column_stack((rgb,np.ones(len(rgb))))
            ax.add_collection3d(Poly3DCollection(
                faces,facecolors=rgba,edgecolors='none',linewidths=0,
                antialiaseds=False,alpha=1.0,zsort='average',rasterized=True,zorder=2))
            if view=='side':
                # A plate viewed along its grooves is edge-on. Trace its
                # actual grooved profile, behind the opaque ball surface.
                yy=np.linspace(-27,27,5401)
                dist=np.min(abs(yy[:,None]-np.arange(-28,28.01,3.5)),axis=1)
                zz=-.4*np.maximum(0,1-dist/.4)
                profile=np.column_stack((np.zeros_like(yy),yy,zz))@rotation.T
                ax.plot(*profile.T,color='#1c1c1c',lw=.85,zorder=1)
                ax.set(xlim=(-29,29),ylim=(-57,5),zlim=(-30,35))
                ax.set_box_aspect((58,62,65),zoom=zoom)
                ax.view_init(elev=0,azim=0)
                if col==0:
                    ax.annotate('',xy=(.40,.83),xytext=(.12,.83),
                                xycoords='axes fraction',
                                arrowprops=dict(arrowstyle='->',lw=.75,color='#1c1c1c'))
                    ax.text2D(.13,.88,r'$v_0$',transform=ax.transAxes,fontsize=7)
            else:
                ax.set(xlim=(-29,29),ylim=(-29,29),zlim=(-4,59))
                ax.set_box_aspect((58,58,63),zoom=zoom)
                ax.view_init(elev=16,azim=-63)
            ax.set_proj_type('ortho');ax.set_axis_off()
            if boxes is None:
                ax.set_title(f'{model}, {t*1000:.3f} ms',pad=-5)
            manifest.append(dict(model=model,frame=k,time_ms=t*1000,surface_triangles=len(tri)))
    return manifest


def main(view='side'):
    plt.rcParams.update({'font.family':'serif','font.size':11,'pdf.fonttype':42})
    fig=plt.figure(figsize=(13,5.9),facecolor='white')
    manifest=draw_surface_sequence(fig,view=view)
    fig.subplots_adjust(left=.005,right=.995,bottom=.025,top=.94,wspace=-.10,hspace=.02)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/'surface_sequence.pdf',dpi=600)
    fig.savefig(OUT/'surface_sequence.png',dpi=300)
    plt.close(fig)
    (HERE/'surface_sequence_manifest.json').write_text(json.dumps(dict(mesh='fine',deformation_scale=1,view=view,impact_angle_deg_from_plate=83,field='deformed nodal coordinates; neutral illumination, no stress contour',frames=manifest),indent=2)+'\n')

