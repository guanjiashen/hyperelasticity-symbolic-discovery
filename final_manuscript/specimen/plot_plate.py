"""Reconstruct the Fig. 6B and SI mesh panels from the primary PySR plate states."""
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from plate import HERE, ROOT, EXAMPLE, load_module, digest


def main():
    layout = load_module("plate_layout", ROOT / "r3_checks/quadratic_specimen_main/figures.py")
    layout.HERE = HERE
    recovery = load_module("plate_recovery", EXAMPLE / "postprocess.py")
    field = load_module("field_panel", HERE.parent / "calculix_accuracy_20261123/plot_manuscript_update.py")
    mesh = load_module("mesh_plot", HERE.parent / "calculix_matched_mesh_20261123/plot_two_term_mesh_comparison.py")
    cases = [layout.case(name, recovery) for name in ("coarse", "fine")]
    row = cases[0]
    xy = row["current"]
    height = np.ptp(xy[:, 1])
    scale = 2.9*.95/(1.02*height)
    metadata = dict(saved_width_in=field.PUBLISHED_FIELD_SIZE_PT[0]/72,
                    saved_height_in=field.PUBLISHED_FIELD_SIZE_PT[1]/72,
                    in_per_mm=scale, specimen_bottom_from_pdf_bottom_in=.03700980392156869,
                    deformed_height_mm=height, deformed_top_mm=xy[:, 1].max(),
                    deformed_bottom_mm=xy[:, 1].min(), display_gauge_height_cm=5.2,
                    source=(HERE / "coarse/selected_state.npz").relative_to(ROOT).as_posix())
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)
        field.OUT = mesh.OUT = output
        (output / "fig3_calculix_field_scale.json").write_text(json.dumps(metadata, indent=2) + "\n")
        field.field_panel(dict(points=xy, stretch=row["stretch"], triangles=row["triangles"],
                               boundary=xy[row["boundary"]]), preserve_layout=True)
        layout.render_compact(row, field.fs, output)
        mesh.render(cases)
        hashes = {}
        for file in sorted(output.iterdir()):
            shutil.copyfile(file, ROOT / "figs" / file.name)
            hashes[file.name] = digest(file)
        (HERE / "figure_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    display = metadata["display_gauge_height_cm"]/height
    print(f"Geometry display scale {display:.9f} cm/mm; origin ({2.35+31*display:.6f}, {4.05+82.5*display:.6f})")
    print(f"Predicted gauge height {height:.6f} mm")


if __name__ == "__main__":
    main()
