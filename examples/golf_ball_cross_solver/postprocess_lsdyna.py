"""Extract manuscript golf-ball comparison data from an LS-DYNA run.

The deck uses g, mm, ms and N, with positive z directed away from the plate.
For MPP, convert the binout family with lsl2a_dp.e before running this script.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
TIME = re.compile(rf"^\s*time\s*=\s*({NUMBER})", re.IGNORECASE)
MATERIAL = re.compile(r"^\s*mat\.#\s*=\s*(\d+)\b", re.IGNORECASE)
FORCE = re.compile(
    rf"^\s*(slave|master)\s+(\d+)\s+time\s*=?\s*({NUMBER})"
    rf"\s+x\s*=?\s*({NUMBER})\s+y\s*=?\s*({NUMBER})\s+z\s*=?\s*({NUMBER})",
    re.IGNORECASE,
)
MATSUM_FIELDS = {
    key: re.compile(rf"(?<!\S){re.escape(key)}\s*=\s*({NUMBER})", re.IGNORECASE)
    for key in ("inten", "kinen", "z-mom", "hgeng", "+mass")
}
GLSTAT_FIELDS = {
    key: re.compile(rf"^\s*{re.escape(key)}[.\s]+({NUMBER})", re.IGNORECASE)
    for key in ("time step", "sliding interface energy", "total energy / initial energy", "added mass")
}


def float_value(value):
    return float(value.replace("D", "E").replace("d", "e"))


def ascii_database(run_dir, name):
    for directory in (run_dir, run_dir / "ascii_export"):
        exact = directory / name
        if exact.is_file() and exact.stat().st_size:
            return exact
        archive = directory / (name + ".gz")
        if archive.is_file() and archive.stat().st_size:
            return archive
        candidates = [p for p in directory.glob(f"*.{name}") if p.stat().st_size]
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise ValueError(f"Multiple {name} outputs in {directory}")
    raise FileNotFoundError(f"ASCII {name} not found in {run_dir} or ascii_export/")


def open_ascii(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return path.open(encoding="ascii", errors="replace")


def strict_rows(rows, source):
    array = np.asarray(rows, dtype=float)
    if len(array) < 2 or not np.isfinite(array).all():
        raise ValueError(f"{source}: fewer than two usable states or nonfinite values")
    if (np.diff(array[:, 0]) <= 0).any():
        raise ValueError(f"{source}: timestamps are not strictly increasing")
    return array.T


def read_rcforc(path, contact_id, ball_side):
    with open_ascii(path) as source:
        rows = [
            (float_value(row[3]), float_value(row[6]))
            for line in source
            if (row := FORCE.match(line)) is not None
            and row[1].lower() == ball_side
            and int(row[2]) == contact_id
        ]
    return strict_rows(rows, f"{path}, {ball_side} contact {contact_id}")


def read_matsum(path, ball_ids):
    states = {}
    state = None
    material = None
    with open_ascii(path) as source:
        for line in source:
            time = TIME.match(line)
            if time:
                stamp = float_value(time[1])
                if stamp in states:
                    raise ValueError(f"{path}: duplicate time {stamp}")
                state = states[stamp] = {}
                material = None
                continue
            entry = MATERIAL.match(line)
            if entry and state is not None:
                number = int(entry[1])
                material = state.setdefault(number, {}) if number in ball_ids else None
            if material is not None:
                for key, pattern in MATSUM_FIELDS.items():
                    field = pattern.search(line)
                    if field:
                        material[key] = float_value(field[1])
    rows = []
    for stamp, state in states.items():
        try:
            ball_materials = [state[number] for number in ball_ids]
            required = [sum(m[key] for m in ball_materials) for key in ("inten", "kinen", "z-mom")]
        except KeyError as err:
            raise ValueError(f"{path}: missing ball part or field {err} at {stamp} ms") from err
        checks = [sum(m.get(key, 0.0) for m in ball_materials) for key in ("hgeng", "+mass")]
        rows.append((stamp, *required, *checks))
    return strict_rows(rows, path)


def read_glstat(path):
    values = {key: [] for key in GLSTAT_FIELDS}
    with open_ascii(path) as source:
        for line in source:
            for key, pattern in GLSTAT_FIELDS.items():
                field = pattern.match(line)
                if field:
                    values[key].append(float_value(field[1]))
    if not all(values[key] for key in GLSTAT_FIELDS if key != "added mass"):
        raise ValueError(f"{path}: expected time step, contact energy and energy ratio")
    time_step = values["time step"]
    ratio = np.asarray(values["total energy / initial energy"])
    sliding = np.asarray(values["sliding interface energy"]) / 1000
    return dict(
        min_time_step_ns=float(np.min(time_step) * 1e6),
        max_time_step_ns=float(np.max(time_step) * 1e6),
        final_glstat_energy_drift_percent=float(100 * (ratio[-1] - 1)),
        max_abs_glstat_energy_drift_percent=float(100 * np.max(np.abs(ratio - 1))),
        peak_abs_sliding_interface_energy_J=float(np.max(np.abs(sliding))),
        peak_abs_global_added_mass_g=max((abs(mass) for mass in values["added mass"]), default=0.0),
    )


def read_d3plot(path, ball_ids, fields_npz):
    try:
        from lasso.dyna import ArrayType as A, D3plot
    except ImportError as error:
        raise RuntimeError("Install lasso-python to extract normal diameter from d3plot") from error
    arrays_to_read = [A.global_timesteps, A.node_displacement]
    if fields_npz is not None:
        arrays_to_read.append(A.element_solid_stress)
    arrays = D3plot(str(path), state_array_filter=arrays_to_read).arrays
    time = arrays[A.global_timesteps]
    part_ids = arrays.get(A.part_ids, arrays.get(A.part_titles_ids))
    if part_ids is None:
        raise ValueError(f"{path}: d3plot has no part identifiers")
    solid_parts = part_ids[arrays[A.element_solid_part_indexes]]
    if not set(ball_ids).issubset(solid_parts):
        raise ValueError(f"{path}: ball part IDs {ball_ids} are not present in solid elements")
    solid_mask = np.isin(solid_parts, ball_ids)
    connectivity = arrays[A.element_solid_node_indexes][solid_mask]
    node_indexes = np.unique(connectivity)
    position = arrays[A.node_displacement][:, node_indexes]
    reference = arrays[A.node_coordinates][node_indexes]
    if not np.allclose(position[0], reference, atol=1e-4, rtol=0):
        raise ValueError(f"{path}: first state differs from reference geometry")
    diameters = np.ptp(position[..., 2], axis=1)
    tetrahedra = np.searchsorted(node_indexes, connectivity[:, :4])
    reference_cells = reference[tetrahedra]
    reference_det = np.linalg.det(reference_cells[:, 1:] - reference_cells[:, :1])
    if np.any(reference_det <= 0) or not np.all(connectivity[:, 3:] == connectivity[:, 3:4]):
        raise ValueError(f"{path}: expected positively oriented four-node ball elements")
    groove_centers = np.arange(-28, 28.01, 3.5)
    field_audit = []
    for stamp, points in zip(time, position):
        cells = points[tetrahedra]
        deformed_det = np.linalg.det(cells[:, 1:] - cells[:, :1])
        jacobian = deformed_det / reference_det
        # Match the manuscript's vertical overlap with the reconstructed groove profile.
        distance = np.min(np.abs(points[:, 1:2] - groove_centers), axis=1)
        plate_z = -0.4 * np.maximum(0.0, 1.0 - distance / 0.4)
        overlap = plate_z - points[:, 2]
        field_audit.append(dict(
            time_ms=float(stamp),
            min_J=float(jacobian.min()),
            max_J=float(jacobian.max()),
            nonpositive_J_elements=int(np.count_nonzero(jacobian <= 0)),
            volume_change_percent=float(100 * (deformed_det.sum() / reference_det.sum() - 1)),
            max_geometric_penetration_mm=float(max(0.0, overlap.max())),
            min_z_mm=float(points[:, 2].min()),
            max_z_mm=float(points[:, 2].max()),
        ))
    if fields_npz is not None:
        stress = arrays[A.element_solid_stress][:, solid_mask]
        sx, sy, sz, txy, tyz, txz = np.moveaxis(stress, -1, 0)
        von_mises = np.sqrt(
            0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
            + 3 * (txy**2 + tyz**2 + txz**2)
        )
        np.savez_compressed(
            fields_npz,
            time_ms=time,
            points_mm=position,
            connectivity=tetrahedra,
            parts=solid_parts[solid_mask],
            von_mises_MPa=von_mises.max(axis=-1),
        )
    return (*strict_rows(list(zip(time, diameters)), path), field_audit)


def write_csv(path, header, *columns):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(zip(*columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="LS-DYNA result directory")
    parser.add_argument("output_dir", type=Path, help="Directory for extracted CSV and JSON")
    parser.add_argument("--ball-ids", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--mass-g", type=float, default=45.93)
    parser.add_argument("--contact-id", type=int, default=1)
    parser.add_argument("--ball-side", default="slave", choices=("slave", "master"))
    parser.add_argument("--end-time-ms", type=float, default=1.0)
    parser.add_argument("--d3plot", type=Path, help="Override d3plot family base filename")
    parser.add_argument("--no-fields", action="store_true", help="Read history only")
    parser.add_argument("--fields-npz", action="store_true", help="Also save full deformed ball and stress arrays")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rcforc_path = ascii_database(args.run_dir, "rcforc")
    matsum_path = ascii_database(args.run_dir, "matsum")
    time, force = read_rcforc(rcforc_path, args.contact_id, args.ball_side)
    mat_time, internal, kinetic, momentum, hourglass, added_mass = read_matsum(matsum_path, args.ball_ids)
    for source, timestamps in ((rcforc_path, time), (matsum_path, mat_time)):
        interval = np.median(np.diff(timestamps))
        if timestamps[0] > 1e-5 or timestamps[-1] < args.end_time_ms - 1.1 * interval:
            raise ValueError(f"{source}: output does not cover the requested interval")
    # User units give momentum in g mm/ms and energy in N mm.
    # Independently calculated ball velocity checks the sign of contact force.
    velocity = np.interp(time, mat_time, momentum) / args.mass_g
    if velocity[0] >= 0:
        raise ValueError("Ball must have negative initial z velocity")
    peak_force = float(force.max())
    threshold = max(0.01, 0.001 * peak_force)
    active = np.flatnonzero(force > threshold)
    if active.size == 0 or abs(force.min()) > peak_force:
        raise ValueError("No valid positive-z resultant; check the selected contact and ball side")
    if active[-1] >= len(time) - 1:
        raise ValueError("The run ends before the ball loses contact")
    rebound = float(np.mean(velocity[max(active[-1] + 1, len(time) * 4 // 5) :]))
    strain_j = np.interp(time, mat_time, internal) / 1000
    kinetic_j = np.interp(time, mat_time, kinetic) / 1000
    impulse = float(np.sum(0.5 * (force[1:] + force[:-1]) * np.diff(time))) / 1000
    momentum_change = float((momentum[-1] - momentum[0]) / 1000)
    energy_drift = 100 * ((strain_j + kinetic_j) / kinetic_j[0] - 1)
    metrics = dict(
        rcforc=str(rcforc_path),
        matsum=str(matsum_path),
        initial_energy_J=float(kinetic_j[0]),
        mass_g=args.mass_g,
        peak_force_N=peak_force,
        peak_force_time_ms=float(time[np.argmax(force)]),
        min_force_N=float(force.min()),
        force_threshold_N=threshold,
        contact_start_ms=float(time[active[0]]),
        contact_end_ms=float(time[active[-1]]),
        contact_duration_ms=float(time[active[-1]] - time[active[0]]),
        initial_normal_speed_m_s=float(velocity[0]),
        rebound_normal_speed_m_s=rebound,
        restitution=float(-rebound / velocity[0]),
        peak_strain_energy_J=float(strain_j.max()),
        normal_contact_impulse_N_s=impulse,
        normal_momentum_change_N_s=momentum_change,
        final_impulse_momentum_error_percent=float(100 * (impulse / momentum_change - 1)),
        final_ie_ke_drift_percent=float(energy_drift[-1]),
        max_abs_IE_KE_energy_drift_percent=float(np.max(np.abs(energy_drift))),
        peak_hourglass_energy_J=float(np.max(np.abs(hourglass)) / 1000),
        peak_added_mass_g=float(np.max(np.abs(added_mass))),
        final_time_ms=float(time[-1]),
        physical_rebound=bool(rebound > 0 and force.min() >= -threshold),
    )
    try:
        glstat_path = ascii_database(args.run_dir, "glstat")
    except FileNotFoundError:
        pass
    else:
        metrics.update(read_glstat(glstat_path))
    if not args.no_fields:
        d3plot_path = args.d3plot or ascii_database(args.run_dir, "d3plot")
        npz = (args.output_dir / "fields.npz") if args.fields_npz else None
        field_time, diameter, field_audit = read_d3plot(d3plot_path, args.ball_ids, npz)
        interval = np.median(np.diff(field_time))
        if field_time[0] > 1e-5 or field_time[-1] < args.end_time_ms - 1.1 * interval:
            raise ValueError(f"{d3plot_path}: field output does not cover the requested interval")
        metrics.update(
            d3plot=str(d3plot_path),
            initial_axial_diameter_mm=float(diameter[0]),
            max_axial_compression_mm=float(diameter[0] - diameter.min()),
            max_axial_compression_time_ms=float(field_time[np.argmin(diameter)]),
            compression_field_interval_ms=float(interval),
            min_J_over_frames=min(frame["min_J"] for frame in field_audit),
            max_J_over_frames=max(frame["max_J"] for frame in field_audit),
            max_nonpositive_J_elements_over_frames=max(frame["nonpositive_J_elements"] for frame in field_audit),
            max_geometric_penetration_mm=max(frame["max_geometric_penetration_mm"] for frame in field_audit),
            field_audit=field_audit,
        )
        write_csv(args.output_dir / "fields.csv", ("time_ms", "normal_diameter_mm"), field_time, diameter)
    write_csv(
        args.output_dir / "history.csv",
        ("time_ms", "normal_force_N", "normal_velocity_m_s", "strain_energy_J", "kinetic_energy_J"),
        time,
        force,
        velocity,
        strain_j,
        kinetic_j,
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
