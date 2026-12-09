"""Translate the manuscript golf-ball mesh into a self-contained LS-DYNA input."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fields(*items):
    return ",".join(str(item) for item in items) + "\n"


def short_real(value):
    for digits in range(10, 2, -1):
        token = f"{value:.{digits}g}"
        if token.startswith("0."):
            token = token[1:]
        if len(token) <= 10:
            return token
    raise ValueError(f"Value does not fit a keyword field: {value}")


def write_node_set(out, set_id, ids):
    out.write("*SET_NODE_LIST\n")
    out.write(fields(set_id))
    for start in range(0, len(ids), 8):
        out.write(fields(*ids[start:start + 8]))


def write_input(geometry, destination, mesh, shear, stop, soft, penalty, contact):
    model = Path(__file__).resolve().parent / "inputs" / mesh / "model.json"
    meta = json.loads(model.read_text(encoding="utf-8"))
    with np.load(geometry) as data:
        ball = data["points"].copy()
        ball[:, 2] += .15 - np.min(ball[:, 2])
        cells = data["cells"]
        parts = data["parts"]
        surface_nodes = np.unique(data["outer_triangles"]) + 1
        plate = data["plate_points"]
        facets = data["plate_triangles"]
    if contact == "offset":
        plate[:, 2] += .05

    volumes = np.linalg.det(ball[cells[:, 1:]] - ball[cells[:, :1]]) / 6
    if np.any(volumes <= 0):
        raise ValueError("Source ball has a nonpositive tetrahedron")
    if np.any(np.cross(plate[facets[:, 1]] - plate[facets[:, 0]],
                       plate[facets[:, 2]] - plate[facets[:, 0]])[:, 2] <= 0):
        raise ValueError("Plate facets must face the ball")
    density = meta["uniform_density_Mg_mm3"] * 1e6
    if abs(np.sum(volumes) * density - 45.93) > 1.e-8:
        raise ValueError("Mesh mass differs from the manuscript")
    shear_core = (meta["common_core_energy_scale"] if shear == "energy"
                  else meta["core_initial_shear_MPa"])
    shear_cover = (meta["common_cover_energy_scale"] if shear == "energy"
                   else meta["cover_initial_shear_MPa"])
    dt = 25.e-6  # ms, or 25 ns
    vy = 67.056 * np.cos(np.deg2rad(83))
    vz = -67.056 * np.sin(np.deg2rad(83))

    with destination.open("w", encoding="ascii", newline="\n") as out:
        out.write("*KEYWORD\n*TITLE\n")
        out.write(f"Two-piece dimpled golf ball / fixed V-grooved plate - native MAT127 - {mesh}\n")
        out.write("$ Units: g, mm, ms, N, MPa, N-mm\n")
        out.write("*CONTROL_TERMINATION\n")
        out.write(fields(stop))
        out.write("*CONTROL_TIMESTEP\n$#  dtinit    tssfac      isdo    tslimt     dt2ms      lctm     erode     ms1st\n")
        out.write(fields(dt, 0.9, 0, 0, 0, 80, 0, 0))
        out.write("*DEFINE_CURVE\n")
        out.write(fields(80))
        out.write(fields(0.0, dt))
        out.write(fields(stop, dt))
        out.write("*CONTROL_BULK_VISCOSITY\n")
        out.write(fields(1.10, .05))
        out.write("*CONTROL_ENERGY\n")
        out.write(fields(2, 2, 2, 2))
        out.write("*DATABASE_BINARY_D3PLOT\n")
        out.write(fields(.025))
        for keyword in ("RCFORC", "MATSUM", "GLSTAT", "SLEOUT"):
            out.write(f"*DATABASE_{keyword}\n")
            out.write(fields(.001, 1))
        out.write("*SECTION_SOLID\n")
        out.write(fields(1, 10))
        out.write("*SECTION_SHELL\n")
        out.write(fields(3, 2))
        out.write(fields(.1, .1, .1, .1))

        for index, title, bulk, g in [
            (1, "AB core", meta["core_bulk_MPa"], shear_core),
            (2, "AB cover", meta["cover_bulk_MPa"], shear_cover),
        ]:
            out.write("*MAT_127_TITLE\n" + title + "\n")
            out.write(fields(index, short_real(density), short_real(bulk), short_real(g), 25))
            out.write(fields(0, 0, 0))
        out.write("*MAT_RIGID_TITLE\nFixed grooved plate\n")
        out.write(fields(3, .00785, 210000, .3))
        out.write(fields(1, 7, 7))
        out.write(fields(0, 0, 0))
        for index, section, title in ((1, 1, "Ball core"), (2, 1, "Ball cover"), (3, 3, "Rigid V-grooved plate")):
            out.write("*PART\n" + title + "\n")
            out.write(fields(index, section, index))

        out.write("*NODE\n")
        for i, (x, y, z) in enumerate(np.vstack((ball, plate)), 1):
            out.write(f"{i:8d}{x:16.9E}{y:16.9E}{z:16.9E}\n")
        out.write("*ELEMENT_SOLID\n")
        for eid, (part, cell) in enumerate(zip(parts, cells), 1):
            row = [eid, part, *(cell + 1), *([cell[-1] + 1] * 4)]
            out.write("".join(f"{value:8d}" for value in row) + "\n")
        out.write("*ELEMENT_SHELL\n")
        for eid, face in enumerate(facets, len(cells) + 1):
            row = [eid, 3, *(face + len(ball) + 1), face[-1] + len(ball) + 1]
            out.write("".join(f"{value:8d}" for value in row) + "\n")

        write_node_set(out, 100, np.arange(1, len(ball) + 1))
        write_node_set(out, 101, surface_nodes)
        out.write("*INITIAL_VELOCITY\n")
        out.write(fields(100, 0, 0, 0, 0))
        out.write(fields(0, short_real(vy), short_real(vz), 0, 0, 0))
        prefix = "AUTOMATIC_" if contact == "automatic" else ""
        out.write(f"*CONTACT_{prefix}NODES_TO_SURFACE_ID\n")
        out.write(f"{1:10d}Dimpled cover against grooved plate\n")
        out.write("$#    ssid      msid     sstyp     mstyp    sboxid    mboxid       spr       mpr\n")
        out.write(fields(101, 3, 4, 3, 0, 0, 0, 0))
        out.write("$#      fs        fd        dc        vc       vdc    penchk        bt        dt\n")
        out.write(fields(0, 0, 0, 0, 0, 0, 0, 1.e20))
        out.write("$#     sfs       sfm       sst       mst      sfst      sfmt       fsf       vsf\n")
        out.write(fields(penalty, penalty, 0, .1, 1, 1, 1, 1))
        out.write("$#    soft    sofscl    lcidab    maxpar     sbopt     depth     bsort    frcfrq\n")
        out.write(fields(soft, .1 * penalty, 0, 1.025, 0, 0, 0, 1))
        out.write("$#  penmax    thkopt    shlthk     snlog      isym     i2d3d    sldthk    sldstf\n")
        if contact == "offset":
            out.write(fields(0, 2, 0, 1, 0, 0, 0, 0))
        else:
            out.write(fields(8, 1, 2, 1, 0, 0, 0, 0))
        out.write("*END\n")

    audit = dict(mesh=mesh, units="g, mm, ms, N, MPa", ball_nodes=len(ball),
                 outer_nodes=len(surface_nodes), rigid_shells=len(facets),
                 ball_tetrahedra=int(len(cells)),
                 core_tetrahedra=int(np.count_nonzero(parts == 1)),
                 cover_tetrahedra=int(np.count_nonzero(parts == 2)),
                 source_geometry_sha256=hashlib.sha256(geometry.read_bytes()).hexdigest(),
                 deck_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                 mass_g=float(np.sum(volumes) * density), density_g_mm3=density,
                 velocity_mm_ms=[0, float(vy), float(vz)], core_g_MPa=shear_core,
                 cover_g_MPa=shear_cover, material_n=25, material_g_mapping=shear,
                 stiffness_scale=penalty, contact_soft=soft, contact_type=contact,
                 core_k_MPa=meta["core_bulk_MPa"], cover_k_MPa=meta["cover_bulk_MPa"],
                 control_dt_ns=25, stop_ms=stop)
    destination.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--mesh", choices=("coarse", "fine"), required=True)
    parser.add_argument("--shear", choices=("energy", "initial"), default="energy")
    parser.add_argument("--stop", type=float, default=1.)
    parser.add_argument("--soft", type=int, default=0)
    parser.add_argument("--penalty", type=float, default=1.)
    parser.add_argument("--contact", choices=("automatic", "thickness", "offset"), default="automatic")
    args = parser.parse_args()
    write_input(args.source, args.destination, args.mesh, args.shear, args.stop, args.soft, args.penalty, args.contact)
