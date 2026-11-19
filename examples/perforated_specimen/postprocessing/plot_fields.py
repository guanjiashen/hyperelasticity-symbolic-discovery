from pathlib import Path
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize
from geometry import *
import figstyle as fs
HERE = OUT = None
def load_experiment(path):
    import csv
    rows = list(csv.DictReader(path.open()))
    return (np.array([float(r['path_position_mm']) for r in rows]),
            np.array([float(r['maximum_principal_stretch']) for r in rows]))
ORIGINAL = None
def save(fig, name, tight=False):
    opts = {'bbox_inches': 'tight', 'pad_inches': .01} if tight else {}
    fig.savefig(OUT / f'{name}.pdf', **opts)
    fig.savefig(OUT / f'{name}.png', dpi=300, facecolor='white', **opts)
    plt.close(fig)

def validation_panel(coarse):
    sx, sy = load_experiment(ORIGINAL / 'zhan_fig11_experiment.csv')
    fig, ax = plt.subplots(figsize=(2.45, 3.27))
    fig.subplots_adjust(left=.23, right=.96, bottom=.45/3.27, top=1-.19/3.27)
    ax.scatter(sx, sy, s=13, facecolor='white', edgecolor=fs.INK2, lw=.7,
               zorder=4, label='Experiment')
    for i, (a, b) in enumerate(coarse['path_segments']):
        ax.plot(coarse['path_position'][a:b], coarse['path_stretch'][a:b],
                color=fs.C_ACCENT, lw=1.2, label='Simulation' if i == 0 else None)
    fs.style_axes(ax)
    ax.set(xlabel=r'Path position $s$ (mm)',
           ylabel=r'Max. principal stretch $\lambda_1$', xlim=(0, 62),
           ylim=(1, 1.06 * max(sy.max(), coarse['path_stretch_max'])), xticks=[0, 20, 40, 60])
    ax.legend(frameon=False, loc='upper center', fontsize=7)
    save(fig, 'fig3_validation')

def field_panel(coarse):
    case = HERE / 'coarse'
    points, cells, node_ids = read_legacy_vtk(case / 'selected_state.vtk')
    nodes = read_msh2_nodes(case / 'figure10.msh')
    original = np.asarray([nodes.get(int(i), [np.nan]*3) for i in node_ids])
    faces, owners = front_surface(cells, original)
    stretches = maximum_stretch_from_geometry(cells, original, points)
    projected = nodal_projection(faces, owners, original, stretches)
    assert np.isfinite(projected[np.asarray(faces)]).all()
    norm = Normalize(1., coarse['cell_stretch_max'])
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    fig.set_dpi(400)
    ax.tripcolor(points[:, 0], points[:, 1], np.asarray(faces), projected,
                 shading='gouraud', cmap=fs.FIELD_CMAP, norm=norm, rasterized=True)
    ax.add_collection(LineCollection(coarse['deformed_boundary'], colors='black', linewidths=.65, zorder=4))
    ax.set_aspect('equal')
    ax.autoscale()
    ax.margins(.01)
    ax.axis('off')
    fig.subplots_adjust(left=0, right=.84, bottom=0, top=.95)
    ax.apply_aspect()
    box = ax.get_position()
    cax = fig.add_axes([box.x1+.025, box.y0+.1*box.height, .022, .8*box.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=fs.FIELD_CMAP), cax=cax)
    cb.set_label(r'max. principal stretch $\lambda_1$', fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5, width=.5, length=2)
    cb.outline.set_linewidth(.5)
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    y0, y1 = ax.get_ylim()
    scale = ax.get_position().height * fig.get_figheight() / (y1-y0)
    bottom = ax.get_position().y0 * fig.get_figheight() + (-82.5-y0)*scale - (tight.y0-.01)
    ys = np.concatenate([np.asarray(seg)[:, 1] for seg in coarse['deformed_boundary']])
    info = {'saved_width_in': tight.width+.02, 'saved_height_in': tight.height+.02,
            'in_per_mm': scale, 'specimen_bottom_from_pdf_bottom_in': bottom,
            'deformed_height_mm': float(ys.max()-ys.min()),
            'deformed_top_mm': float(ys.max()), 'deformed_bottom_mm': float(ys.min()),
            'stretch_definition': 'largest singular value of reconstructed full 3D F',
            'source': str(HERE/'coarse/selected_state.vtk')}
    (OUT / 'fig4_field_scale.json').write_text(json.dumps(info, indent=2)+'\n')
    save(fig, 'fig4_field', tight=True)
    return info

def si_path_panel(cases):
    sx, sy = load_experiment(ORIGINAL / 'zhan_fig11_experiment.csv')
    fig, ax = plt.subplots(figsize=(4.35, 3.30), constrained_layout=True)
    ax.scatter(sx, sy, s=20, facecolors='white', edgecolors='.25', linewidths=.7,
               zorder=4, label='Experiment')
    for mesh, style, color, label in [('coarse', '--', '.45', 'Coarse mesh'),
                                      ('fine', '-', 'black', 'Refined mesh')]:
        data = cases[mesh]
        for i, (a, b) in enumerate(data['path_segments']):
            ax.plot(data['path_position'][a:b], data['path_stretch'][a:b],
                    ls=style, color=color, lw=1.25, label=label if i == 0 else None)
    ax.set(xlabel=r'Position along the reference path, $s$ (mm)',
           ylabel=r'Maximum principal stretch, $\lambda_1$', xlim=(0, 62),
           ylim=(1, 1.04 * max(sy.max(), *(v['path_stretch_max'] for v in cases.values()))))
    ax.grid(True, color='.86', lw=.55, ls='--')
    ax.legend(frameon=False, loc='upper center')
    save(fig, 'heterogeneous_cann_csr_path_mesh_comparison', tight=True)

def si_stress_panel():
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 5.3))
    norm = Normalize(0, 2.6, clip=True)
    summary = {}
    for ax, mesh, meshfile, title in zip(axes, ['coarse', 'fine'],
            ['figure10.msh', 'figure10_fine.msh'], ['(a) Coarse mesh', '(b) Refined mesh']):
        case = HERE / mesh
        points, cells, ids = read_legacy_vtk(case / 'selected_state.vtk')
        nodes = read_msh2_nodes(case / meshfile)
        original = np.array([nodes.get(int(i), [np.nan]*3) for i in ids])
        faces, owners = front_surface(cells, original)
        tokens = (case / 'selected_state.vtk').read_text(encoding='ascii').split()
        start = tokens.index('3DELEM_Von_Mises') + 5
        stress = np.array(tokens[start:start+len(cells)], dtype=float)
        start = tokens.index('3DELEM_Stress') + 2
        tensor = np.array(tokens[start:start+9*len(cells)], dtype=float).reshape(-1, 3, 3)
        dev = tensor - np.trace(tensor, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3
        calculated = np.sqrt(1.5*np.sum(dev*dev, axis=(1, 2)))
        assert np.allclose(stress[owners], calculated[owners], rtol=2e-4, atol=1e-6)
        values = stress[owners]
        coll = PolyCollection([points[list(face), :2] for face in faces], array=values,
                cmap='viridis', norm=norm, edgecolors='none', linewidths=0,
                antialiaseds=False, rasterized=True)
        ax.add_collection(coll)
        ax.add_collection(LineCollection(boundary_segments(faces, points), colors='.2', linewidths=.4))
        ax.autoscale()
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title, fontsize=10)
        summary[mesh] = {'front_surface_von_mises_min_mpa': float(values.min()),
                         'front_surface_von_mises_max_mpa': float(values.max()),
                         'color_limit_mpa': [0, 2.6],
                         'clipped_front_surface_faces': int(np.sum(values > 2.6))}
    fig.subplots_adjust(left=.03, right=.84, bottom=.03, top=.92, wspace=.12)
    cax = fig.add_axes([.87, .15, .025, .65])
    cb = fig.colorbar(coll, cax=cax, ticks=[0, .5, 1, 1.5, 2, 2.6])
    cb.set_label('von Mises stress (MPa)', fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5, width=.5, length=2)
    cb.outline.set_linewidth(.5)
    save(fig, 'heterogeneous_von_mises_mesh_comparison', tight=True)
    return summary

def update_workflow(scale):
    path = OUT / 'fig3-workflow.tex'
    text = path.read_text(encoding='utf-8')
    text = text.replace('Stress-guided pruning and final constitutive law',
                        'Sparse symbolic selection and final constitutive law')
    start = text.index('    \\Psi={}')
    end = text.index('  \\end{aligned}', start)
    text = text[:start] + ('    \\Psi={}&0.0168\\,(I_1^2-9)\\\\\n'
                           '           &-1.1407\\!\\left(\\frac{I_1}{I_2^3}-\\frac19\\right).\n') + text[end:]
    height = scale['saved_height_in'] / scale['in_per_mm'] * .047
    baseline = 2-scale['specimen_bottom_from_pdf_bottom_in'] / scale['in_per_mm'] * .047
    text = re.sub(r'\(8,[\d.]+\)\n  \{\\includegraphics\[height=[\d.]+cm\]\{figs/fig4_field.pdf\}\}',
                   lambda _: f'(8,{baseline:.6f})\n  '+'{'+f'\\includegraphics[height={height:.6f}cm]'+'{figs/fig4_field.pdf}}', text)
    path.write_text(text, encoding='utf-8')
