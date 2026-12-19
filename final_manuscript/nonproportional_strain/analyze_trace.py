"""Compare the USER01 strain input with the prescribed total logarithmic strain."""
import json
from pathlib import Path
import argparse

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--case", type=Path, default=Path(__file__).resolve().parent)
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
times = trace[:, 2]
left_errors = []
right_errors = []
stress_errors = []
max_strain = 0.0
max_stress = 0.0
for row in trace:
    t = row[2]
    eps = skew_from_trace(row[4], row[5], row[6], row[7], row[8], row[9])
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
    C = F.T @ F
    E_left = 0.5 * log_sym(B)
    E_right = 0.5 * log_sym(C)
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

print(json.dumps({
    "samples": len(trace),
    "time_range_s": [float(times.min()), float(times.max())],
    "max_abs_trace_minus_left_log_strain": max(left_errors),
    "max_abs_trace_minus_right_log_strain": max(right_errors),
    "max_abs_true_left_log_strain": max_strain,
    "max_abs_stress_difference_MPa": max(stress_errors),
    "max_abs_true_stress_MPa": max_stress,
    "trace_duplicate_times": int(len(times) - len(np.unique(times))),
}, indent=2))
