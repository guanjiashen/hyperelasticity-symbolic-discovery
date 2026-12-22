"""Check USER01 stresses and the EPS or FPS input against prescribed kinematics."""
import json
from pathlib import Path
import argparse

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--case", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--fps", action="store_true", help="Check Ismstr=10 deformation gradients instead of EPS")
args = parser.parse_args()
CASE = args.case.resolve()
reference = json.loads((CASE / "reference.json").read_text())
L = reference["L"]
T = reference["T"]
N = reference["samples"]
STRETCH_AMP = reference["stretch_amp"]
SHEAR_AMP = reference["shear_amp"]


def strain_path(t):
    u = t / T
    lam = 1.0 + STRETCH_AMP * u
    gam = SHEAR_AMP * u ** 2
    alpha = lam ** -0.5
    return lam, gam, alpha


def table_values(name, t):
    if name == "stretch":
        return np.interp(t, grid, stretch)
    if name == "shear":
        return np.interp(t, grid, shear)
    return np.interp(t, grid, transverse)


grid = np.linspace(0.0, T, N)
lam_t, gam_t, alpha_t = strain_path(grid)
stretch = lam_t - 1.0
shear = gam_t
transverse = alpha_t - 1.0


def log_sym(A):
    w, V = np.linalg.eigh(A)
    return V @ np.diag(np.log(w)) @ V.T


def skew_from_trace(epsxx, epsyy, epszz, epsxy, epsyz, epszx):
    A = np.zeros((3, 3))
    A[0, 0], A[1, 1], A[2, 2] = epsxx, epsyy, epszz
    A[0, 1] = A[1, 0] = 0.5 * epsxy
    A[1, 2] = A[2, 1] = 0.5 * epsyz
    A[0, 2] = A[2, 0] = 0.5 * epszx
    return A


trace = np.loadtxt(CASE / "run/user_eps_trace.txt")
if trace.shape != (N - 1, 32) or not np.isfinite(trace).all():
    raise ValueError("Incomplete or nonfinite USER01 trace")
times = trace[:, 2]
np.testing.assert_allclose(times, grid[:-1], rtol=1e-9, atol=1e-14)
fps_error = 0.0
left_errors = []
right_errors = []
stress_errors = []
max_strain = 0.0
max_stress = 0.0
for row in trace:
    t = row[2]
    f1 = table_values("stretch", t)
    f2 = table_values("shear", t)
    f3 = table_values("transverse", t)
    lam = 1.0 + f1
    gam = f2
    alpha = 1.0 + f3
    F = np.array([[lam, gam, 0.0],
                  [0.0, alpha, 0.0],
                  [0.0, 0.0, alpha]])
    B = F @ F.T
    if args.fps:
        # USER01 writes xx, yy, zz, xy, yz, zx, yx, zy, xz in columns 10:19.
        observed_f = row[[10, 13, 18, 16, 11, 14, 15, 17, 12]].reshape(3, 3)
        fps_error = max(fps_error, np.max(np.abs(observed_f - F)))
    else:
        eps = skew_from_trace(*row[4:10])
        E_left = 0.5 * log_sym(B)
        E_right = 0.5 * log_sym(F.T @ F)
        left_errors.append(np.max(np.abs(eps - E_left)))
        right_errors.append(np.max(np.abs(eps - E_right)))
        max_strain = max(max_strain, np.max(np.abs(E_left)))
    # Core model in examples/golf_ball_cross_solver/models/SR.json.
    i1 = np.trace(B)
    w1 = 7.485819903635214 + 3.0 * 0.00082131519728048078 * i1 ** 2
    p = 1436.1156136765403 * (1.0 - 1.0 / np.linalg.det(F))
    sig = 2.0 * w1 * (B - (i1 / 3.0) * np.eye(3)) + p * np.eye(3)
    sign = np.array([
        [row[25], row[28], row[30]],
        [row[28], row[26], row[29]],
        [row[30], row[29], row[27]],
    ])
    stress_errors.append(np.max(np.abs(sign - sig)))
    max_stress = max(max_stress, np.max(np.abs(sig)))

report = {
    "samples": len(trace),
    "time_range_s": [float(times.min()), float(times.max())],
    "max_abs_stress_difference_MPa": max(stress_errors),
    "max_abs_true_stress_MPa": max_stress,
    "trace_duplicate_times": int(len(times) - len(np.unique(times))),
}
if args.fps:
    if fps_error > 1e-12:
        raise ValueError(f"FPS does not match the prescribed deformation gradient: {fps_error}")
    report["max_abs_FPS_minus_F"] = fps_error
else:
    report.update(max_abs_trace_minus_left_log_strain=max(left_errors),
                  max_abs_trace_minus_right_log_strain=max(right_errors),
                  max_abs_true_left_log_strain=max_strain)
print(json.dumps(report, indent=2, allow_nan=False))
