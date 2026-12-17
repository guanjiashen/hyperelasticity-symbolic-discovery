"""Verify the archived CalculiX response and optionally plot its numerical panels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from postprocess import REC, cell_stretches, front_geometry, load_mesh, path_recovery
from run import CASES

HERE = Path(__file__).resolve().parent
PROJECTION = "explicit_style_LS_area_triangles"


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_case(case):
    result = HERE / "results" / case
    mesh_name, increments, duration = CASES[case]
    mesh = load_mesh(HERE / "inputs" / mesh_name)
    with np.load(result / "selected_state.npz") as state:
        np.testing.assert_array_equal(mesh["node_ids"], state["node_ids"])
        displacements = state["U"]
    summary = json.loads((result / "summary.json").read_text())
    path_rows, experimental_rows, metrics, _ = path_recovery(mesh, displacements)
    archived_path = csv_rows(result / "path.csv")
    np.testing.assert_allclose([row[PROJECTION] for row in path_rows],
                               [float(row[PROJECTION]) for row in archived_path],
                               rtol=0, atol=1e-12, equal_nan=True)
    for name in (PROJECTION, "direct_gradient"):
        assert metrics[name]["points"] == 28
        np.testing.assert_allclose(metrics[name]["rmse"], summary["metrics"][name]["rmse"],
                                   rtol=0, atol=1e-12)
    history = csv_rows(result / "history.csv")
    assert len(history) == increments + 1
    np.testing.assert_allclose(float(history[-1]["time_s"]), duration, rtol=0, atol=1e-12)
    force = np.array([float(row["total_top_constraint_force_N"]) for row in history])
    displacement = np.array([float(row["grip_displacement_mm"]) for row in history])
    bracket = np.flatnonzero((force[:-1] < 20) & (force[1:] >= 20))[0]
    grip = np.interp(20, force[bracket:bracket + 2], displacement[bracket:bracket + 2])
    np.testing.assert_allclose(grip, summary["state_selection"]["grip_displacement_mm"],
                               rtol=0, atol=1e-12)
    print(f"{case}: 20 N grip displacement {grip:.8f} mm, path RMSE {metrics[PROJECTION]['rmse']:.10f}")
    return mesh, displacements, path_rows, experimental_rows


def verify_loading_controls(cases):
    records = HERE / "results"

    def read_history(case):
        return np.genfromtxt(records / case / "history.csv", names=True, delimiter=",")

    history, finer = (read_history(case) for case in ("coarse", "coarse_half_dt"))
    force_key = "total_top_constraint_force_N"
    finer_force = np.interp(history["time_s"], finer["time_s"], finer[force_key])
    normalized_force = 100 * np.linalg.norm(history[force_key] - finer_force) / np.linalg.norm(finer_force)

    path, finer_path = (cases[case][2] for case in ("coarse", "coarse_half_dt"))
    np.testing.assert_array_equal([row["s_mm"] for row in path], [row["s_mm"] for row in finer_path])
    difference = np.array([a[PROJECTION] - b[PROJECTION] for a, b in zip(path, finer_path)])
    difference = difference[np.isfinite(difference)]
    path_rms = np.sqrt(np.mean(difference**2))
    expected = json.loads((records / "time_convergence_coarse.json").read_text())
    assert len(difference) == expected["common_recovered_path_samples"]
    np.testing.assert_allclose(normalized_force, expected["normalized_force_RMS_percent_of_half_step_force_RMS"])
    np.testing.assert_allclose(path_rms, expected["20N_recovered_path_RMS"], rtol=0, atol=1e-12)
    print(f"Half step: force RMS {normalized_force:.6f}%, recovered path RMS {path_rms:.10f}")

    crossover = json.loads((records / "fig6_provenance.json").read_text())["archived_case_records"]
    for case, key in (("coarse", "coarse"), ("coarse_slower", "slower")):
        data = read_history(case)
        upper = np.flatnonzero(data[force_key] >= 20)[0]
        force = data[force_key][upper - 1:upper + 1]
        kinetic = np.interp(20, force, data["kinetic_energy_Nmm"][upper - 1:upper + 1])
        strain = np.interp(20, force, data["strain_energy_Nmm"][upper - 1:upper + 1])
        percent = 100 * kinetic / strain
        np.testing.assert_allclose(percent, crossover[key]["kinetic_percent_of_strain"])
        print(f"{case}: kinetic/strain energy at 20 N {percent:.6f}%")


def verify_newton():
    records = json.loads((HERE / "results/newton/convergence_summary.json").read_text())
    for entry in records["times"]:
        residuals = entry["production_residuals_N"]
        errors = [value["first_update_error_mm"] for value in entry["scales"] if value["epsilon_mm"] > 0]
        orders = np.log2(np.array(errors[1:]) / errors[:-1])
        assert len(residuals) == 3 and np.all(np.diff(residuals) < 0)
        np.testing.assert_allclose(orders, 2, rtol=0, atol=0.001)
        print(f"Newton at {entry['time_s']:.3f} s: local orders {orders}")
    return records


def plot(cases, newton, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.tri import Triangulation

    figure, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for axis, case in zip(axes[0], ("coarse", "fine")):
        mesh, u, path, observed = cases[case]
        surface = front_geometry(mesh)
        projected = REC.area_project(surface, cell_stretches(mesh, u))
        vertices = np.unique(surface["triangles"])
        triangles = np.searchsorted(vertices, surface["triangles"])
        deformed = (mesh["X"] + u)[vertices]
        grid = Triangulation(deformed[:, 0], deformed[:, 1], triangles)
        field = axis.tripcolor(grid, projected[vertices], shading="gouraud", vmin=1, vmax=2.6)
        axis.set(title=case.title(), xlabel="x (mm)", ylabel="y (mm)", aspect="equal",
                 xlim=(-38, 38), ylim=(-84, 60))
        axes[0, 2].plot([row["s_mm"] for row in path], [row[PROJECTION] for row in path],
                       label=case.title())
    figure.colorbar(field, ax=list(axes[0, :2]), label="Maximum principal stretch")
    covered = [row for row in observed if row["comparison_point"]]
    axes[0, 2].scatter([row["s_mm"] for row in covered],
                      [row["experiment_stretch"] for row in covered],
                      facecolors="none", edgecolors="black", s=14, label="Experiment")
    axes[0, 2].set(xlabel="Path position (mm)", ylabel="Maximum principal stretch")
    height = newton["reference_length_mm"]
    for entry in newton["times"]:
        label = f"{entry['time_s']:.3f} s"
        residuals = np.asarray(entry["production_residuals_N"])
        axes[1, 0].semilogy(range(len(residuals)), residuals / residuals[0], "o-", label=label)
        scales = [row for row in entry["scales"] if row["epsilon_mm"] > 0]
        axes[1, 1].loglog([row["epsilon_mm"] / height for row in scales],
                          [row["first_update_error_mm"] / height for row in scales],
                          "o-", label=label)
    axes[1, 0].set(xlabel="Newton update", ylabel="Normalized residual", xticks=(0, 1, 2))
    axes[1, 1].set(xlabel="Perturbation / specimen height", ylabel="Single-update error / specimen height")
    axes[1, 2].set_axis_off()
    for axis in (*axes[0, 2:], *axes[1, :2]):
        axis.legend()
    figure.savefig(output)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Output path for the numerical panels.")
    args = parser.parse_args()
    cases = {case: load_case(case) for case in CASES}
    verify_loading_controls(cases)
    newton = verify_newton()
    if args.plot:
        plot(cases, newton, args.plot)


if __name__ == "__main__":
    main()
