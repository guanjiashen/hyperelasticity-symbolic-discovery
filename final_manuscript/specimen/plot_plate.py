"""Reconstruct the plate field, validation and mesh panels for Fig. 6 and the SI."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.transforms import Bbox
import numpy as np

from plate import HERE, ROOT, EXAMPLE, load_module
from metrics import FIELD

sys.path.insert(0, str(ROOT / "examples/discovery"))
import figstyle as fs

PUBLISHED_FIELD_SIZE_PT = (127.5375679305, 199.8)
COLOR_LIMITS = (1., 2.6)
METHOD = FIELD


def case(level, post, source=HERE):
    data = source / level
    summary = json.loads((data / "summary.json").read_text())
    read = lambda name: np.genfromtxt(data / name, names=True, delimiter=",")
    experiment, path = read("experimental_points.csv"), read("path.csv")
    mesh = post.load_mesh(EXAMPLE / "inputs" / level)
    with np.load(data / "selected_state.npz") as selected:
        np.testing.assert_equal(mesh["node_ids"], selected["node_ids"])
        displacement = selected["U"]
    surface = post.front_geometry(mesh)
    nodal = post.REC.area_project(surface, post.cell_stretches(mesh, displacement))
    mask = experiment["comparison_point"] == 1
    points = post.reference_positions(experiment["s_mm"])
    recovered = post.REC.triangle_sample(surface, nodal, points, post.locate_points(mesh, points))
    assert mask.sum() == 28
    np.testing.assert_allclose(recovered[mask], experiment[FIELD][mask], atol=1e-12, rtol=0)
    rmse = np.sqrt(np.mean((recovered[mask] - experiment["experiment_stretch"][mask])**2))
    np.testing.assert_allclose(rmse, summary["metrics"][FIELD]["rmse"], atol=1e-13, rtol=0)
    assert not np.any(np.isfinite(path[FIELD][path["true_geometry_covered"] == 0]))
    front = np.unique(surface["triangles"])
    tri = np.searchsorted(front, surface["triangles"])
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    unique, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    xy = (mesh["X"] + displacement)[front, :2]
    return dict(entry={"mesh": level}, current=xy, triangles=tri, boundary=unique[count == 1],
                stretch=nodal[front], experiment=experiment, path=path, mask=mask)


def render_compact(row, fs, folder):
    fs.use_latex_fonts()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
    w, h = 6.55, 6.4
    fig, ax = plt.subplots(figsize=(w/2.54, h/2.54))
    fig.subplots_adjust(left=1.449/w, right=1-.0945/w, bottom=.8/h, top=1-.4/h)
    exp, mask, path = row["experiment"], row["mask"], row["path"]
    ax.scatter(exp["s_mm"][mask], exp["experiment_stretch"][mask], s=10, facecolor="white",
               edgecolor=fs.INK2, lw=.6, zorder=4, label="Experiment")
    ax.plot(path["s_mm"], path[FIELD], color=fs.C_ACCENT, lw=1., label="Prediction")
    fs.style_axes(ax)
    ax.set(xlabel=r"Path position $s$ (mm)", ylabel=r"Max. principal stretch $\lambda_1$",
           xlim=(0,62), ylim=(1,2.6), xticks=[0,20,40,60], yticks=[1,1.4,1.8,2.2,2.6])
    ax.tick_params(length=2, pad=1.5)
    ax.xaxis.labelpad = ax.yaxis.labelpad = 2
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.), fontsize=7,
              handlelength=1.5, handletextpad=.4, columnspacing=1., ncol=2, borderaxespad=0, borderpad=.2)
    fs.prepare_latex_text(fig)
    base = folder / "fig3_calculix_validation_compact"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=400, facecolor="white")
    plt.close(fig)


def field_panel(surface, folder, old):
    fs.use_latex_fonts()
    norm = Normalize(1., 2.6)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    fig.set_dpi(400)
    points = surface['points']
    ax.tripcolor(points[:, 0], points[:, 1], surface['triangles'], surface['stretch'],
                 shading='gouraud', cmap=fs.FIELD_CMAP, norm=norm, rasterized=True)
    ax.add_collection(LineCollection(surface['boundary'], colors='black', linewidths=.65, zorder=4))
    ax.set_aspect('equal')
    ax.autoscale()
    ax.margins(.01)
    ax.axis('off')
    fig.subplots_adjust(left=0, right=.84, bottom=0, top=.95)
    ax.apply_aspect()
    box = ax.get_position()
    cax = fig.add_axes([box.x1 + .025, box.y0 + .1 * box.height, .022, .8 * box.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=fs.FIELD_CMAP), cax=cax,
                      ticks=np.arange(1., 2.600001, .2))
    cb.set_label(r'max. principal stretch $\lambda_1$', fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5, width=.5, length=2)
    cb.outline.set_linewidth(.5)
    fs.prepare_latex_text(fig)
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    y0, y1 = ax.get_ylim()
    scale = ax.get_position().height * fig.get_figheight() / (y1 - y0)
    assert abs(scale - old['in_per_mm']) < 1.e-13
    crop_y = (ax.get_position().y0 * fig.get_figheight()
              + (-82.5 - y0) * scale
              - old['specimen_bottom_from_pdf_bottom_in'])
    crop = Bbox.from_bounds(ax.get_position().x0 * fig.get_figwidth() - .01,
                            crop_y, *(value / 72 for value in PUBLISHED_FIELD_SIZE_PT))
    if tight.x1 > crop.x1 + 1.e-7 or tight.y1 > crop.y1 + 1.e-7:
        raise ValueError(f'LaTeX field labels exceed the frozen publication crop: {tight.extents}, {crop.extents}')
    fig.savefig(folder / "fig3_calculix_field.pdf", dpi=100, bbox_inches=crop, pad_inches=0)
    fig.savefig(folder / "fig3_calculix_field.png", dpi=300, bbox_inches=crop, pad_inches=0)
    plt.close(fig)


def specimen_axes(ax, deformed=False):
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-69, 5)
    ax.set_ylim(-94, 65 if deformed else 5)
    ax.axis('off')
    ax.plot([-59, -39], [-88, -88], color=fs.INK, lw=.8)
    ax.text(-49, -90, '20 mm', ha='center', va='top', fontsize=6.5)


def panel_title(ax, title):
    ax.set_title(title, fontsize=8, pad=8, loc='center')


def render(results, folder):
    fs.use_latex_fonts()
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7})
    fig = plt.figure(figsize=(7.2, 3.8))
    field_grid = fig.add_gridspec(1, 2, left=.065, right=.51,
                                 top=.87, bottom=.14, wspace=.04)
    axes = [fig.add_subplot(field_grid[0, c]) for c in range(2)]
    axes.append(fig.add_axes([.646, .28, .334, .59]))
    norm = Normalize(*COLOR_LIMITS, clip=True)
    colors, styles = [fs.C_ACCENT, fs.PATHS['PS'][0]], ['-', '--']
    for i, result in enumerate(results):
        label = result['entry']['mesh'].capitalize()
        ax = axes[i]
        triangles = result['triangles']
        xy = result['current']
        ax.tripcolor(xy[:, 0], xy[:, 1], triangles, result['stretch'],
                     shading='gouraud', cmap=fs.FIELD_CMAP, norm=norm, rasterized=True)
        ax.add_collection(LineCollection(xy[result['boundary']], colors=fs.INK, linewidths=.65))
        specimen_axes(ax, deformed=True)
        panel_title(ax, f'{label} prediction')
        axes[2].plot(result['path']['s_mm'], result['path'][METHOD],
                        color=colors[i], ls=styles[i], lw=1.25,
                        label=f'Prediction ({label.lower()})')
    ax = axes[2]
    exp, mask = results[0]['experiment'], results[0]['mask']
    ax.scatter(exp['s_mm'][mask], exp['experiment_stretch'][mask], s=13,
               facecolor='white', edgecolor=fs.INK2, lw=.7, zorder=5, label='Experiment')
    ax.set(xlabel=r'Path position $s$ (mm)', ylabel=r'Max. principal stretch $\lambda_1$',
           xlim=(0, 62), ylim=(1., 2.8), xticks=[0, 20, 40, 60])
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[2], *handles[:2]], [labels[2], *labels[:2]],
               frameon=False, loc='upper center', handlelength=2.2)
    panel_title(ax, 'Path comparison at 20 N')
    fs.style_axes(ax)
    for letter, left in [('A', .055), ('B', .646)]:
        fig.text(left - .018, .945, letter,
                 fontsize=10, fontweight='bold', ha='left', va='bottom')
    cax = fig.add_axes([.1075, .10, .36, .025])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=fs.FIELD_CMAP),
                      cax=cax, orientation='horizontal', extend='neither',
                      ticks=[1., 1.4, 1.8, 2.2, 2.6])
    cb.set_label(r'Max. principal stretch $\lambda_1$', fontsize=7, labelpad=2)
    cb.ax.tick_params(labelsize=6.5, width=.5, length=2)
    cb.outline.set_linewidth(.5)
    fs.prepare_latex_text(fig)
    fig.canvas.draw()
    field_positions = [ax.get_position() for ax in axes[:2]]
    display = {
        'figure_size_in': fig.get_size_inches().tolist(),
        'field_axes_bounds': [list(p.bounds) for p in field_positions],
        'field_display_scale_in_per_mm': [p.height * fig.get_figheight() / 159
                                          for p in field_positions],
        'field_center_spacing_in': (field_positions[1].x0 + field_positions[1].width / 2
                                    - field_positions[0].x0 - field_positions[0].width / 2)
                                   * fig.get_figwidth(),
    }
    output = folder / 'si_calculix_two_term_mesh'
    fig.savefig(output.with_suffix('.pdf'), dpi=400)
    fig.savefig(output.with_suffix('.png'), dpi=300, facecolor='white')
    plt.close(fig)
    return [output.with_suffix('.pdf'), output.with_suffix('.png')], display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/figures")
    parser.add_argument("--source", type=Path, default=HERE, help="Folder with coarse/ and fine/ results")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    recovery = load_module("plate_recovery", EXAMPLE / "postprocess.py")
    cases = [case(name, recovery, args.source) for name in ("coarse", "fine")]
    row = cases[0]
    xy = row["current"]
    height = np.ptp(xy[:, 1])
    scale = 2.9*.95/(1.02*height)
    metadata = dict(saved_width_in=PUBLISHED_FIELD_SIZE_PT[0]/72,
                    saved_height_in=PUBLISHED_FIELD_SIZE_PT[1]/72,
                    in_per_mm=scale, specimen_bottom_from_pdf_bottom_in=.03700980392156869,
                    deformed_height_mm=height, deformed_top_mm=xy[:, 1].max(),
                    deformed_bottom_mm=xy[:, 1].min(), display_gauge_height_cm=5.2,
                    source="coarse/selected_state.npz")
    (output / "fig3_calculix_field_scale.json").write_text(json.dumps(metadata, indent=2) + "\n")
    field_panel(dict(points=xy, stretch=row["stretch"], triangles=row["triangles"],
                     boundary=xy[row["boundary"]]), output, metadata)
    render_compact(row, fs, output)
    render(cases, output)
    display = metadata["display_gauge_height_cm"]/height
    print(f"Geometry display scale {display:.9f} cm/mm; origin ({2.35+31*display:.6f}, {4.05+82.5*display:.6f})")
    print(f"Predicted gauge height {height:.6f} mm")


if __name__ == "__main__":
    main()
