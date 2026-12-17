"""Render manuscript surface and section sequences from LS-DYNA AB and OpenRadioss SR."""

import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


TIMES = np.array([0.0, 0.125, 0.225, 0.525, 0.675])
EXAMPLE = Path(__file__).resolve().parent
LEGACY_GOLF = EXAMPLE.parent / "golf_ball_impact"


def get_data(mesh, volumetric="miehe"):
    with np.load(LEGACY_GOLF / "inputs" / mesh / "geometry.npz") as archive:
        geometry = dict(archive)
    with np.load(EXAMPLE / "results" / mesh / "section_frames.npz") as archive:
        runs = {}
        models = ("AB",) if volumetric == "quadratic" else ("AB", "SR")
        for name in models:
            times = archive[name + "_time_ms"]
            if not np.allclose(times, TIMES, rtol=0, atol=0.00006):
                raise ValueError(f"{name} does not contain the selected frame times")
            coords = archive[name + "_points_mm"]
            cells = archive[name + "_cells"]
            stresses = archive[name + "_stress_MPa"]
            node_ids = archive[name + "_node_ids"]
            if len(cells) != len(geometry["cells"]):
                raise ValueError(f"{name} connectivity differs from the reference mesh")
            runs[name] = [
                (time, points, cells, stress, node_ids)
                for time, points, stress in zip(times, coords, stresses, strict=True)
            ]
    if volumetric == "quadratic":
        with np.load(EXAMPLE / "results" / "quadratic" / mesh / "section_fields.npz") as archive:
            times, coords, stresses = (archive[key] for key in ("times", "coords", "stresses"))
        if (coords.shape != (len(TIMES), *geometry["points"].shape)
                or stresses.shape != (len(TIMES), len(geometry["cells"]))):
            raise ValueError(f"{mesh}: quadratic fields do not match the reference mesh")
        if (not np.allclose(times, TIMES, rtol=0, atol=2.501e-5)
                or not np.isfinite(coords).all() or not np.isfinite(stresses).all()):
            raise ValueError(f"{mesh}: invalid quadratic fields")
        ids = np.arange(1, len(geometry["points"]) + 1)
        runs["SR"] = [(t, x, geometry["cells"], stress, ids)
                      for t, x, stress in zip(times, coords, stresses, strict=True)]
    return geometry, runs


def groove_profile():
    y = np.linspace(-27, 27, 5401)
    dist = np.min(np.abs(y[:, None] - np.arange(-28, 28.01, 3.5)), axis=1)
    return np.column_stack((y, -.4 * np.maximum(0, 1 - dist / .4)))


def surface_figure(geometry, runs, rotation, output):
    triangles = geometry["outer_triangles"]
    ref = geometry["points"][triangles]
    orientation = np.sign(np.sum(np.cross(ref[:, 1] - ref[:, 0], ref[:, 2] - ref[:, 0]) *
                                 ref.mean(axis=1), axis=1))
    light = np.array([1., -.65, .85])
    light /= np.linalg.norm(light)
    plate = geometry["plate_points"][geometry["plate_triangles"]]
    centers = plate.mean(axis=1)
    plate = plate[(abs(centers[:, 0]) < 28) & (abs(centers[:, 1]) < 27)] @ rotation.T
    plate_normals = np.cross(plate[:, 1] - plate[:, 0], plate[:, 2] - plate[:, 0])
    plate_normals /= np.linalg.norm(plate_normals, axis=1)[:, None]
    plate_color = np.array([.57, .65, .70]) * (.55 + .45 * np.maximum(0, plate_normals @ light))[:, None]
    yz = groove_profile()
    plate_line = np.column_stack((np.zeros(len(yz)), yz)) @ rotation.T
    fig = plt.figure(figsize=(7.3, 2.05), facecolor="white")
    for i, (model, frames) in enumerate(runs.items()):
        b = (.49, .045)[i]
        fig.text(.057, b + .215, model, ha="right", va="center", fontsize=8, fontweight="bold")
        for j, (_, points, _, _, ids) in enumerate(frames):
            left = .07 + j * .183
            if i == 0:
                fig.text(left + .089, .975, f"{TIMES[j]:.3f} ms", ha="center", va="top", fontsize=7)
            lookup = np.full(ids.max() + 1, -1, int)
            lookup[ids] = np.arange(len(ids))
            mapped = lookup[triangles + 1]
            if (mapped < 0).any():
                raise ValueError(f"{model}: missing outer-surface nodes")
            xyz = points[mapped]
            normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]) * orientation[:, None]
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            shade = .30 + .70 * np.maximum(0, (normals @ rotation.T) @ light)
            color = np.array([.95, .965, .985]) * shade[:, None]
            ax = fig.add_axes([left, b, .178, .43], projection="3d", computed_zorder=False)
            ax.add_collection3d(Poly3DCollection(
                np.concatenate((plate, xyz @ rotation.T)),
                facecolors=np.concatenate((plate_color, color)), edgecolors="none",
                linewidths=0, antialiaseds=False, alpha=1.0, zsort="average", rasterized=True,
                zorder=2))
            ax.plot(*plate_line.T, color="#1c1c1c", lw=.85, zorder=1)
            ax.set(xlim=(-29, 29), ylim=(-57, 5), zlim=(-30, 35))
            ax.set_box_aspect((58, 62, 65), zoom=1.50)
            ax.view_init(elev=0, azim=0)
            ax.set_proj_type("ortho")
            ax.set_axis_off()
            if j == 0:
                ax.annotate("", xy=(.40,.83), xytext=(.12,.83), xycoords="axes fraction",
                            arrowprops={"arrowstyle": "->", "lw": .75, "color": "#1c1c1c"})
                ax.text2D(.13, .88, r"$v_0$", transform=ax.transAxes, fontsize=7)
    fig.savefig(output / "fig2_ab_impact_native_ab.pdf", dpi=600)
    fig.savefig(output / "fig2_ab_impact_native_ab.png", dpi=210)
    plt.close(fig)


def section_figure(runs, section, rotation, output):
    slices = []
    labels = []
    profile = groove_profile() @ rotation.T
    low, high = profile.min(axis=0), profile.max(axis=0)
    for mesh, models in runs.items():
        for model, frames in models.items():
            panels = []
            labels.append(f"{mesh.title()}\n{model}")
            for _, points, cells, values, _ in frames:
                x = points[cells, 0]
                keep = (x.min(axis=1) <= 1e-9) & (x.max(axis=1) >= -1e-9)
                polygons, stress = section(points, cells[keep], values[keep])
                polygons = [polygon @ rotation.T for polygon in polygons]
                point_cloud = np.concatenate(polygons)
                low = np.minimum(low, point_cloud.min(axis=0))
                high = np.maximum(high, point_cloud.max(axis=0))
                panels.append((polygons, stress))
            slices.append(panels)
    pad = .02 * (high - low)
    fig, axes = plt.subplots(4, 5, figsize=(10.6, 8.7))
    fig.subplots_adjust(left=.094, right=.993, top=.952, bottom=.127, wspace=.04, hspace=.04)
    norm = Normalize(0, 25, clip=True)
    for i, (label, row) in enumerate(zip(labels, slices)):
        for j, (polygons, stress) in enumerate(row):
            ax = axes[i, j]
            ax.plot(*profile.T, color="black", lw=.7, zorder=1)
            coll = PolyCollection(polygons, array=stress, cmap="viridis", norm=norm,
                                  edgecolors="none", linewidths=0, antialiaseds=False,
                                  rasterized=True, zorder=2)
            ax.add_collection(coll)
            ax.set(xlim=(low[0]-pad[0], high[0]+pad[0]), ylim=(low[1]-pad[1], high[1]+pad[1]),
                   aspect="equal")
            ax.axis("off")
            if i == 0:
                ax.set_title(f"{TIMES[j]:g} ms", fontsize=11)
            if j == 0:
                ax.text(-.05, .5, label, transform=ax.transAxes, ha="right", va="center", fontsize=11)
    color_axis = fig.add_axes([.34, .091, .32, .013])
    colorbar = fig.colorbar(coll, cax=color_axis, ticks=np.arange(0, 26, 5), orientation="horizontal")
    colorbar.ax.tick_params(labelsize=10)
    colorbar.set_label("von Mises stress (MPa)", fontsize=11)
    fig.savefig(output / "sequence_native_ab.pdf", dpi=600, facecolor="white")
    fig.savefig(output / "sequence_native_ab.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--volumetric", choices=("quadratic", "miehe"), default="quadratic")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    analysis_path = LEGACY_GOLF / "postprocessing" / "analyze.py"
    spec = importlib.util.spec_from_file_location("golf_analysis", analysis_path)
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    assemblies = {mesh: get_data(mesh, args.volumetric) for mesh in ("coarse", "fine")}
    rotation = analysis.side_view_rotation(83.0)
    rotation_3d = np.eye(3)
    rotation_3d[1:, 1:] = rotation
    with plt.rc_context({"font.family": "serif", "pdf.fonttype": 42}):
        surface_figure(*assemblies["fine"], rotation_3d, args.output)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        section_figure({key: pair[1] for key, pair in assemblies.items()}, analysis.section, rotation, args.output)


if __name__ == "__main__":
    main()
