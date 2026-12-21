"""Recompute 20 N crossings and the time-step sensitivity from solver histories."""
import hashlib
import json

import numpy as np

FIELD = "explicit_style_LS_area_triangles"


def read(folder, filename):
    return np.genfromtxt(folder / filename, delimiter=",", names=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def crossing(analysis):
    summary = json.loads((analysis / "summary.json").read_text())
    selected = summary["state_selection"]
    history = read(analysis, "history.csv")
    force = history[summary["force_definition"]]
    upper = np.flatnonzero(force >= 20)[0]
    indices = [upper-1, upper]
    np.testing.assert_allclose(force[indices], selected["bracket_force_N"], atol=1.e-11)
    w = (20 - force[upper-1]) / (force[upper] - force[upper-1])
    np.testing.assert_allclose(w, selected["upper_weight"], rtol=0, atol=1e-11)
    weights = np.array([1-w, w])
    np.testing.assert_allclose(force[indices] @ weights, 20, atol=1.e-11)
    np.testing.assert_allclose(history["grip_displacement_mm"][indices] @ weights,
                               selected["grip_displacement_mm"], rtol=0, atol=1e-10)
    kinetic = history["kinetic_energy_Nmm"][indices] @ weights
    stored = history["strain_energy_Nmm"][indices] @ weights
    return {"selection": selected, "metrics": summary["metrics"], "kinetic_Nmm": kinetic,
            "strain_Nmm": stored, "kinetic_percent_of_strain": 100*kinetic/stored,
            "J": summary["sampled_J_range"]}


def time_difference(base, finer):
    h1, h2 = [read(p, "history.csv") for p in (base, finer)]
    field = "total_top_constraint_force_N"
    f2 = np.interp(h1["time_s"], h2["time_s"], h2[field])
    rms = lambda x: float(np.sqrt(np.mean(x*x)))
    p1, p2 = [read(p, "path.csv") for p in (base, finer)]
    np.testing.assert_equal(p1["s_mm"], p2["s_mm"])
    mask = np.isfinite(p1[FIELD]) & np.isfinite(p2[FIELD])
    return {"normalized_force_RMS_percent_of_half_step_force_RMS": 100*rms(h1[field]-f2)/rms(f2),
            "common_recovered_path_samples": int(mask.sum()),
            "20N_recovered_path_RMS": rms(p1[FIELD][mask]-p2[FIELD][mask])}
