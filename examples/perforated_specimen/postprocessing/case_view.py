import json
import numpy as np
from geometry import *

def load_case(case_dir: Path, mesh_name: str):
    original_nodes = read_msh2_nodes(case_dir / mesh_name)
    points, cells, node_ids = read_legacy_vtk(case_dir / "selected_state.vtk")
    original = np.asarray(
        [original_nodes.get(int(node_id), [np.nan, np.nan, np.nan]) for node_id in node_ids]
    )
    faces, owners = front_surface(cells, original)
    cell_stretch = maximum_stretch_from_geometry(cells, original, points)
    projected = nodal_projection(faces, owners, original, cell_stretch)
    path_start, path_end = reference_path_endpoints()
    position, _, path_stretch, _ = sample_reference_path(
        faces, original, points, projected, path_start, path_end
    )
    metadata = json.loads((case_dir / "mesh_metadata.json").read_text(encoding="utf-8"))
    state = json.loads((case_dir / "selected_state.json").read_text(encoding="utf-8"))
    return {
        "polygons": [points[list(face), :2] for face in faces],
        "face_stretch": cell_stretch[owners],
        "reference_boundary": boundary_segments(faces, original),
        "deformed_boundary": boundary_segments(faces, points),
        "path_position": position,
        "path_stretch": path_stretch,
        "path_segments": contiguous_valid_segments(np.isfinite(path_stretch)),
        "metadata": metadata,
        "state": state,
        "cell_stretch_max": float(np.nanmax(cell_stretch)),
        "path_stretch_min": float(np.nanmin(path_stretch)),
        "path_stretch_max": float(np.nanmax(path_stretch)),
        "path_stretch_max_s": float(position[np.nanargmax(path_stretch)]),
    }
