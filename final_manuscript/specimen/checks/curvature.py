"""Evaluate the new SR kernel on the last accepted NN8 deformation field."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BULK = json.loads((HERE.parents[1] / "source/pysr_primary.json").read_text(encoding="utf-8"))["bulk_modulus_MPa"]
EXAMPLE = ROOT / "examples/calculix_perforated"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def energy(f, model):
    assert model == 1
    c = f.T * f
    j = mp.det(f)
    i1 = sum(c[k, k] for k in range(3))
    x = i1 / j**(mp.mpf(2)/3)
    y = (i1**2-sum(c[k, l]*c[l, k] for k in range(3) for l in range(3)))/(2*j**(mp.mpf(4)/3))
    return (mp.mpf("0.017142607")*(x*x-9) - mp.mpf("1.0762817")*(x*x/y**4-mp.mpf(1)/9)
            + mp.mpf(str(BULK))*(j-1-mp.log(j)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--neural-states", required=True, type=Path)
    parser.add_argument("--library", type=Path, help="Override the comparison library under --work")
    args = parser.parse_args()
    post = load("plate_post", EXAMPLE / "postprocess.py")
    core = load("acoustic_scan", ROOT / "final_manuscript/neural_comparison/support/scan_material.py")
    if core.K != BULK:
        raise ValueError("Curvature scan and specimen model use different bulk moduli")
    core.mp_energy = energy
    mesh = post.load_mesh(EXAMPLE / "inputs/coarse")
    geo = post.gauss_geometry(mesh, rule="native2")
    states = post.DYNAMIC.load_states(args.neural_states, mesh)
    u = states["U"][-1]
    f = (np.eye(3) + np.einsum("eai,egaj->egij", u[mesh["indices"]], geo["gradients"])).reshape(-1, 3, 3)
    assert len(f) == 5924
    path = args.library or args.work / "timing_evaluation/build/libcomparison.so"
    lib = core.Library(path)
    material = [lib.material(1, fi) for fi in f]
    w = np.array([r[0] for r in material])
    s = core.stress_matrix(np.array([r[1] for r in material]))
    tangent = core.tensor4(np.array([r[2] for r in material]))
    minima, normal, transverse, transverse_normal, directions = core.scan(f, s, tangent, direction_count=256)
    jac = np.linalg.det(f)
    c = f.swapaxes(1, 2) @ f
    i1 = np.trace(c, axis1=1, axis2=2)
    x = i1 / jac**(2/3)
    y = (i1*i1-np.einsum("pij,pji->p", c, c))/(2*jac**(4/3))
    result = {"bulk_modulus_MPa": BULK,
              "neural_states_sha256": core.sha(args.neural_states),
              "material_library_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "points": len(f), "sampled_directions": directions, "energy_MPa": [w.min(), w.max()],
              "J_range": [jac.min(), jac.max()], "I1bar_range": [x.min(), x.max()],
              "I2bar_range": [y.min(), y.max()]}
    for label, values, n, restricted in (("all", minima, normal, False),
                                         ("constant_volume", transverse, transverse_normal, True)):
        idx = int(np.argmin(values))
        refined, _ = core.refine(f[idx], s[idx], tangent[idx], n[idx], restricted)
        witness = core.validate_direction(f[idx], 1, s[idx], tangent[idx], refined, restricted)
        result[label] = {"minimum_sampled_MPa": values[idx],
                         "negative_points": int(np.count_nonzero(values < -core.NEGATIVE_TOLERANCE)),
                         "element": int(mesh["element_ids"][idx//2]), "ip": idx%2+1, "witness": witness}
    (args.work / "curvature.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["energy_MPa"], result["all"]["minimum_sampled_MPa"], result["all"]["negative_points"])
