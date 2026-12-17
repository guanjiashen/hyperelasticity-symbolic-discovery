"""Compare the compiled plate material with PyTorch differentiation of W(E)."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

PARAMETERS = Path(__file__).resolve().parents[2] / "src/calculix/pysr_primary.json"
MODEL = json.loads(PARAMETERS.read_text(encoding="utf-8"))
BULK = MODEL["bulk_modulus_MPa"]
A = float(MODEL["coefficient_I1_squared_MPa"])
B = float(MODEL["coefficient_I1_squared_over_I2_fourth_MPa"])
M = np.array([1, 1, 1, 2, 2, 2])
INDICES = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
ROWS, COLS = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]


def energy(e):
    c = torch.eye(3, dtype=e.dtype) + 2 * e[INDICES]
    j = torch.linalg.det(c).sqrt()
    x = c.trace() / j ** (2 / 3)
    y = (c.trace() ** 2 - (c @ c).trace()) / (2 * j ** (4 / 3))
    return A * (x*x - 9) + B * (x*x/y**4 - 1/9) + 0.5 * BULK * (j-1)**2


def green(f):
    return ((f.T @ f - np.eye(3))/2)[ROWS, COLS]


def cauchy(f, s):
    return f @ s[INDICES] @ f.T / np.linalg.det(f)


def maximum(a):
    return float(np.abs(a).max())


def evaluate(fn, e):
    e = np.ascontiguousarray(e, dtype=np.float64)
    w, s, d = np.empty(1), np.empty(6), np.empty((6, 6), order="F")
    error = ct.c_int(-1)
    fn(1, e.ctypes.data, BULK, w.ctypes.data, s.ctypes.data, d.ctypes.data, ct.byref(error))
    if error.value or not np.all(np.isfinite(d)):
        raise ValueError(f"Material evaluation failed ({error.value})")
    return w.item(), s, d


def check(fn, f):
    e = green(f)
    w, s, d = evaluate(fn, e)
    t = torch.tensor(e, requires_grad=True)
    gradient = torch.autograd.functional.jacobian(energy, t).numpy() / M
    hessian = torch.autograd.functional.hessian(energy, t).numpy() / np.outer(M, M)
    q = np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]])
    _, sr, _ = evaluate(fn, green(q @ f))
    result = dict(F=f.tolist(), J=np.linalg.det(f), energy=w, stress_max=maximum(s),
                  Wabs=abs(w-energy(t).item()), Sabs=maximum(s-gradient), Dabs=maximum(d-hessian),
                  Sscaled=maximum(s-gradient)/max(1, maximum(gradient)),
                  Dscaled=maximum(d-hessian)/max(1, maximum(hessian)), symmetry=maximum(d-d.T),
                  rotated_cauchy=maximum(cauchy(q @ f, sr) - q @ cauchy(f, s) @ q.T))
    v = np.arange(1., 7.) / np.sqrt(91)
    for h in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
        err = (evaluate(fn, e+h*v)[1] - evaluate(fn, e-h*v)[1])/(2*h) - d @ (M*v)
        result[str(h)] = maximum(err)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True,
                        help="Directory produced by generate_material.py --energy pysr.")
    parser.add_argument("--output", type=Path, help="Optional path for the verification report.")
    args = parser.parse_args()
    generated = args.generated.resolve()
    sources = [generated / "invariant_models.f90", generated / "material_kernel.f90"]
    states = [np.eye(3), np.diag([1.8, 1/np.sqrt(1.8), 1/np.sqrt(1.8)]),
              np.array([[1., .4, 0], [0, 1., 0], [0, 0, 1.]]),
              np.array([[1.2, .31, -.15], [0, .9, .23], [0, 0, .90]]),
              np.array([[.85, -.22, .15], [0, 1.25, .35], [0, 0, .97]])]
    with tempfile.TemporaryDirectory() as temp:
        library = Path(temp) / "check.so"
        subprocess.run(["gfortran", "-O3", "-ffree-line-length-none", "-fPIC", "-shared",
                        *sources, "-o", library], cwd=temp, check=True)
        fn = ct.CDLL(str(library)).material_eval
        fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_double] + 4*[ct.c_void_p]
        fn.restype = None
        rows = [check(fn, f) for f in states]
    maxima = {key: max(row[key] for row in rows) for key in rows[0] if key != "F"}
    assert max(maxima["Sabs"], maxima["Dabs"], maxima["Wabs"], maxima["symmetry"]) < 1e-9
    report = {"source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              "maxima": maxima, "states": rows}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(maxima, indent=2))
