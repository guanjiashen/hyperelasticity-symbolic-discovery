"""Figure 4: polymer-gel pruning/refitting and derivative evaluation cost.

Uses the archived tolerance and timing studies; no new fitting or timing.
Run: python examples/discovery/fig_gel_tolerance.py
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle as fs
from fig_gel_pruning_panels import draw_gel_panels, ANALYSIS, EFFICIENCY

from paths import HERE, OUTPUT, ROOT

OUT = OUTPUT / "fig4-gel-pruning"
SIZE = (7.5, 3.2)


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def main():
    OUTPUT.mkdir(exist_ok=True)
    fs.use_latex_fonts()
    fig = plt.figure(figsize=SIZE)
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set(xlim=(0, 1), ylim=(0, 1))
    bg.axis("off")
    stats = draw_gel_panels(fig, bg)
    fs.prepare_latex_text(fig)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bounds.x0 >= 0 and bounds.y0 >= 0 and bounds.x1 <= SIZE[0] and bounds.y1 <= SIZE[1], bounds
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    provenance = {
        "status": "COMPLETE", "canvas_in": list(SIZE),
        "source_panel_mapping": {"A": "gel prune/refit/energy columns", "B": "gel derivative cost"},
        "panel_statistics": stats,
        "native_content_bbox_in": list(bounds.bounds),
        "source_sha256": hashes([
            Path(__file__), HERE / "fig_gel_pruning_panels.py",
            HERE / "data_to_energy_pruning.py", HERE / "figstyle.py",
            ANALYSIS, EFFICIENCY,
        ]),
        "output_sha256": hashes([OUT.with_suffix(".pdf"), OUT.with_suffix(".png")]),
    }
    OUT.with_name(OUT.name + "-provenance").with_suffix(".json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "output": str(OUT.with_suffix(".pdf")), "canvas_in": SIZE}))


if __name__ == "__main__":
    main()
