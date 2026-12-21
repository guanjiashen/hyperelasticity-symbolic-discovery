"""Directional curvature and independent high-precision energy checks."""
import ctypes as ct
import hashlib
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import minimize

K = 36.3943223324938
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
NN_PATH = Path(__file__).resolve().parents[3] / 'src/neural_models/NN8.json'
NN = json.loads(NN_PATH.read_text())
NN_MODELS = {2: NN, 3: json.loads((NN_PATH.parent / 'NN4x2.json').read_text())}
MODELS = {1: 'SR', 2: 'NN8'}
NEGATIVE_TOLERANCE = 1e-8  # MPa for unit vectors a and N


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


class Library:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        self.pointer = ct.POINTER(ct.c_double)
        self.lib.material_eval.argtypes = [ct.c_int, self.pointer, ct.c_double,
            self.pointer, self.pointer, self.pointer, ct.POINTER(ct.c_int)]
        self.lib.invariant_eval.argtypes = [ct.c_int, ct.c_double, ct.c_double,
            self.pointer, self.pointer, self.pointer, ct.POINTER(ct.c_int)]

    def ptr(self, values):
        return values.ctypes.data_as(self.pointer)

    def material(self, model, f):
        e = (f.T @ f - np.eye(3)) / 2
        e6 = np.array([e[a, b] for a, b in PAIRS])
        w = np.zeros(1); s = np.zeros(6); d = np.zeros((6, 6), order='F')
        error = ct.c_int()
        self.lib.material_eval(model, self.ptr(e6), K, self.ptr(w),
            self.ptr(s), self.ptr(d), ct.byref(error))
        if error.value:
            raise ValueError((model, error.value, f.tolist()))
        return w[0], s, d

    def invariant(self, model, i1, i2):
        w = np.zeros(1); g = np.zeros(2); h = np.zeros((2, 2), order='F')
        error = ct.c_int()
        self.lib.invariant_eval(model, i1, i2, self.ptr(w), self.ptr(g),
            self.ptr(h), ct.byref(error))
        if error.value:
            raise ValueError((model, error.value))
        return w[0], g, h


def tensor4(d):
    result = np.zeros(d.shape[:-2] + (3, 3, 3, 3))
    for i, (a, b) in enumerate(PAIRS):
        for j, (c, e) in enumerate(PAIRS):
            for x, y in {(a, b), (b, a)}:
                for u, v in {(c, e), (e, c)}:
                    result[..., x, y, u, v] = d[..., i, j]
    return result


def stress_matrix(s):
    result = np.zeros(s.shape[:-1] + (3, 3))
    for i, (a, b) in enumerate(PAIRS):
        result[..., a, b] = result[..., b, a] = s[..., i]
    return result


def acoustic(f, s, c4, n):
    """Q_ij=A_iA,jB N_A N_B, A=dP/dF, including prestress term."""
    q = np.einsum('...ic,...cadb,...a,...b,...jd->...ij', f, c4, n, n, f)
    q += np.einsum('...a,...ab,...b->...', n, s, n)[..., None, None] * np.eye(3)
    return (q + q.swapaxes(-1, -2)) / 2


def transverse_basis(f, n):
    """a.F^-T.N=0 makes det(F+t*a outer N) exactly constant in t."""
    normal = np.einsum('...ji,...j->...i', np.linalg.inv(f), n)
    normal /= np.linalg.norm(normal, axis=-1)[..., None]
    axis = np.eye(3)[np.argmin(np.abs(normal), axis=-1)]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u, axis=-1)[..., None]
    v = np.cross(normal, u)
    return np.stack((u, v), axis=-1)


def sphere_directions(count=256):
    # Hemisphere is sufficient because Q(N)=Q(-N).
    z = (np.arange(count) + .5) / count
    angle = np.arange(count) * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(1 - z*z)
    return np.vstack((np.column_stack((radius*np.cos(angle), radius*np.sin(angle), z)),
                      np.eye(3)))


def describe(values, weights):
    values = np.asarray(values)
    return dict(min=float(values.min()), q01=float(np.quantile(values, .01)),
        q05=float(np.quantile(values, .05)), median=float(np.median(values)),
        q95=float(np.quantile(values, .95)), max=float(values.max()),
        negative_points=int(np.count_nonzero(values < -NEGATIVE_TOLERANCE)),
        negative_reference_volume_fraction=float(weights[values < -NEGATIVE_TOLERANCE].sum()/weights.sum()))


def mp_energy(f, model):
    c = f.T * f
    jac = mp.det(f)
    i1 = sum(c[a, a] for a in range(3))
    i2 = (i1*i1 - sum(c[a,b]*c[b,a] for a in range(3) for b in range(3)))/2
    x, y = i1 / jac**(mp.mpf(2)/3), i2 / jac**(mp.mpf(4)/3)
    if model == 1:
        iso = mp.mpf('0.017142607')*(x*x-9) - mp.mpf('1.0762817')*(x*x/y**4-mp.mpf(1)/9)
    else:
        def network(x, y):
            value = [x, y]
            network_model = NN_MODELS[model]
            for index, layer in enumerate(network_model['layers']):
                value = [mp.mpf(b) + sum(mp.mpf(w)*v for w, v in zip(row, value))
                         for row, b in zip(layer['weight'], layer['bias'])]
                if index < len(network_model['layers'])-1:
                    value = [v if v > 20 else mp.log1p(mp.exp(v)) for v in value]
            return value[0]
        iso = network(x,y)-network(mp.mpf(3),mp.mpf(3))
    return iso + mp.mpf(K)*(jac-1-mp.log(jac))


def validate_direction(f, model, s, c4, n, transverse=False):
    q = acoustic(f, s, c4, n)
    if transverse:
        basis = transverse_basis(f, n)
        values, vectors = np.linalg.eigh(basis.T @ q @ basis)
        a = basis @ vectors[:, 0]
    else:
        values, vectors = np.linalg.eigh(q)
        a = vectors[:, 0]
    curvature = float(values[0])
    mp.mp.dps = 60
    fm = mp.matrix([[mp.mpf(float(value)) for value in row] for row in f])
    dm = mp.matrix([[mp.mpf(float(value)) for value in row] for row in np.outer(a,n)])
    exact = mp.diff(lambda t: mp_energy(fm+t*dm, model), mp.mpf(0), 2)
    actual = float(exact)
    relative = abs(actual-curvature)/max(1, abs(actual))
    assert relative < 2e-10, (model, curvature, actual, relative)
    finite_differences = []
    origin = mp_energy(fm, model)
    for step in ('0.001', '0.0003', '0.0001', '0.00003', '0.00001'):
        h = mp.mpf(step)
        difference = (mp_energy(fm+h*dm,model)-2*origin+mp_energy(fm-h*dm,model))/(h*h)
        finite_differences.append(dict(step=float(h), curvature_MPa=float(difference),
            scaled_error=float(abs(difference-exact)/max(1,abs(exact)))))
    assert finite_differences[-1]['scaled_error'] < 2e-6
    return dict(curvature_MPa=curvature, independent_60digit_energy_derivative_MPa=actual,
        scaled_error=relative, polarization_a=a.tolist(), reference_direction_N=n.tolist(),
        independent_central_energy_second_finite_differences=finite_differences,
        isochoric_rank_one=transverse,
        determinant_directional_relative_derivative=float(a @ np.linalg.inv(f).T @ n),
        F=f.tolist())


def scan(f, s, c4, direction_count=256):
    count = len(f)
    minima = np.full(count, np.inf); transverse_min = minima.copy()
    arg = np.zeros((count,3)); transverse_arg = arg.copy()
    inverse = np.linalg.inv(f)
    # Also include all exact principal reference directions at each material point.
    _, principal = np.linalg.eigh(f.swapaxes(1,2) @ f)
    directions = sphere_directions(direction_count)
    for index in range(len(directions)+3):
        n = np.broadcast_to(directions[index], (count,3)) if index < len(directions) else principal[:,:,index-len(directions)]
        q = acoustic(f, s, c4, n)
        value = np.linalg.eigvalsh(q)[:,0]
        update = value < minima
        minima[update] = value[update]; arg[update] = n[update]
        normal = np.einsum('pji,pj->pi', inverse, n)
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        axis = np.eye(3)[np.argmin(abs(normal),axis=1)]
        u=np.cross(normal,axis); u/=np.linalg.norm(u,axis=1)[:,None]
        v=np.cross(normal,u); basis=np.stack((u,v),axis=-1)
        projected=np.einsum('pim,pij,pjn->pmn',basis,q,basis)
        value = np.linalg.eigvalsh(projected)[:,0]
        update = value < transverse_min
        transverse_min[update] = value[update]; transverse_arg[update]=n[update]
    return minima, arg, transverse_min, transverse_arg, len(directions)+3


def refine(f, s, c4, start, transverse):
    def objective(v):
        n=v/np.linalg.norm(v)
        q=acoustic(f,s,c4,n)
        if transverse:
            basis=transverse_basis(f,n); q=basis.T@q@basis
        return float(np.linalg.eigvalsh(q)[0])
    # This is a local refinement, not a certified exhaustive directional minimum.
    answer=minimize(objective,start,method='BFGS',options=dict(gtol=1e-9,maxiter=120))
    n=answer.x/np.linalg.norm(answer.x)
    if objective(n)>objective(start): n=start
    return n, dict(method='local unconstrained normalized-direction BFGS',
        success=bool(answer.success), message=str(answer.message), evaluations=int(answer.nfev))


def f_from_e6(e6):
    """Return the positive square root of C for valid rows and an SPD mask.

    Taking polar rotation R=I loses no acoustic eigenvalue information for the
    objective isotropic energy; it does change reported spatial polarization.
    """
    e6=np.asarray(e6,dtype=float)
    c=np.broadcast_to(np.eye(3),(len(e6),3,3)).copy()
    for i,(a,b) in enumerate(PAIRS):
        c[:,a,b]+=2*e6[:,i]
        if a!=b: c[:,b,a]+=2*e6[:,i]
    values,vectors=np.linalg.eigh(c)
    valid=np.isfinite(values).all(axis=1)&(values[:,0]>0)
    f=np.einsum('pij,pj,pkj->pik',vectors[valid],np.sqrt(values[valid]),vectors[valid])
    return f,valid,values
