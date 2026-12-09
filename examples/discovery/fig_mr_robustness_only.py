"""Figure 3: Mooney--Rivlin coefficient recovery and noise sensitivity.

Former MR panels D/E are relabelled A/B. The gel tolerance study is drawn
separately by fig_gel_tolerance.py. All results are read from recorded studies.
Run from any directory: python examples/discovery/fig_mr_robustness_only.py
"""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

import figstyle as fs
import mr_statistics as source
from paths import FIGURE3, HERE, OUTPUT, ROOT

SOURCE = HERE / "mr_statistics.py"
SUMMARY = FIGURE3 / "summary.json.gz"
NOISE = FIGURE3 / "noise_tau06.json.gz"
OUT = OUTPUT / "fig3-mr-robustness"
SIZE = (7.5, 3.2)
MR_HEIGHT = 3.2
MR_BOTTOM = 0.
GRID_ERROR_BOUND_PERCENT = 1.e-12


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_grid_panel(fig, rows, source):
    """Show common roundoff-level accuracy without 49 redundant numbers."""
    stats = source.grid_panel(fig, rows)
    ax = fig.axes[-1]
    values = np.asarray([cell["mean_maximum_error_percent"] for cell in stats["cells"]])
    assert np.all(np.isfinite(values)) and np.all(values < GRID_ERROR_BOUND_PERCENT)
    assert all(cell["comparable_runs"] == 5 for cell in stats["cells"])
    for artist in list(ax.texts):
        artist.remove()
    # Keep the measured percent errors on a fixed 0--1 percent color scale.
    heatmap = ax.images[0]
    heatmap.set_cmap(LinearSegmentedColormap.from_list(
        "coefficient_error_blues", plt.get_cmap("Blues")(np.linspace(.25, .95, 256))))
    heatmap.set_norm(Normalize(vmin=0, vmax=1.))
    ax.set_position((.135, .065, .267, .255))
    ax.grid(which="minor", color="white", lw=1.2)
    color_axis = fig.add_axes((.425, .065, .012, .255))
    colorbar_ticks = np.linspace(0, 1, 6)
    colorbar = fig.colorbar(heatmap, cax=color_axis, ticks=colorbar_ticks)
    colorbar.set_ticklabels([f"{value:g}" for value in colorbar_ticks])
    colorbar.set_label("Mean maximum coefficient error (%)", fontsize=7, labelpad=7)
    colorbar.ax.tick_params(length=2, width=.4, pad=3, labelsize=7)
    colorbar.ax.yaxis.set_minor_locator(plt.NullLocator())
    colorbar.outline.set_linewidth(.4)
    colorbar.outline.set_edgecolor("#9a9a9a")
    for artist in fig.texts:
        if artist.get_text() == "Mean largest coefficient error (%)":
            artist.set_text("Mean maximum coefficient error")
            artist.set_position((.2685, .345))
            artist.set_ha("center")
            artist.set_fontsize(7.6)
    stats.update(
        color_min_percent=0., color_max_percent=1.,
        display_format="continuous fixed 0--1 percent scale; no per-cell annotations",
        accuracy_bound_percent=GRID_ERROR_BOUND_PERCENT,
        observed_minimum_percent=float(values.min()),
        observed_maximum_percent=float(values.max()),
        colorbar=True,
        colorbar_type="linear continuous scale in percent",
        colorbar_ticks_percent=colorbar_ticks.tolist(),
    )
    return stats


def main():
    OUTPUT.mkdir(exist_ok=True)
    summary, rows, grid, original_noise, complete, summary_hash = source.load_summary(SUMMARY)
    noise_summary, revised_noise = source.load_noise_summary(NOISE, summary_hash)
    assert complete
    fs.use_latex_fonts()
    plt.rcParams.update({"font.size": 7.2, "axes.labelsize": 7.2, "axes.titlesize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
    fig = plt.figure(figsize=SIZE)
    panels = {"D": clean_grid_panel(fig, grid, source),
              "E": source.noise_panel(fig, original_noise, revised_noise)}
    check = source.validate_aggregates(summary, noise_summary, panels)
    assert check == "PASS"
    # Preserve the physical size and typography of the original A/B panels.
    scale = 2.45
    for ax in fig.axes:
        x, y, w, h = ax.get_position().bounds
        ax.set_position((x, (MR_BOTTOM+y*scale*MR_HEIGHT)/SIZE[1],
                         w, h*scale*MR_HEIGHT/SIZE[1]))
    for artist in list(fig.texts):
        if artist.get_text() in ("Coefficient recovery", "Noise analysis"):
            artist.remove()
            continue
        x, y = artist.get_position()
        artist.set_position((x, (MR_BOTTOM+y*scale*MR_HEIGHT)/SIZE[1]))
        if artist.get_text() in ("D", "E"):
            artist.set_text({"D": "A", "E": "B"}[artist.get_text()])
    fs.prepare_latex_text(fig)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bounds.x0 >= 0 and bounds.y0 >= 0 and bounds.x1 <= SIZE[0] and bounds.y1 <= SIZE[1], bounds
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    provenance = {
        "status": "COMPLETE", "canvas_in": list(SIZE),
        "source_panel_mapping": {"A": "coefficient recovery", "B": "noise analysis"},
        "summary_aggregate_cross_check": check,
        "unique_terminal_runs": len(rows), "clean_grid_runs": len(grid),
        "displayed_noise_runs_per_tolerance": 20,
        "noise_pruning_tolerances": [.02, .06],
        "panel_statistics": {"A": panels["D"], "B": panels["E"]},
        "native_content_bbox_in": list(bounds.bounds),
        "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
                          for p in (HERE / "fig_mr_robustness_only.py", SOURCE, SUMMARY, NOISE, HERE / "figstyle.py")},
        "output_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
                          for p in (OUT.with_suffix(".pdf"), OUT.with_suffix(".png"))},
    }
    OUT.with_name(OUT.name+"-provenance").with_suffix(".json").write_text(
        json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "validation": check,
                      "output": str(OUT.with_suffix(".pdf")), "canvas_in": SIZE}))


if __name__ == "__main__":
    main()
