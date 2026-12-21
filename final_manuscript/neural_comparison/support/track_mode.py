"""Track the localized signed effective tangent mode across the failed increment."""
from pathlib import Path

import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import eigsh, splu


def inertia(matrix, shift):
    shifted = matrix - shift * eye(matrix.shape[0], format='csc')
    factor = splu(shifted, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0,
                  options={'SymmetricMode': True})
    assert np.array_equal(factor.perm_r, factor.perm_c)
    return np.count_nonzero(factor.U.diagonal() < 0)


def lowest_negative(matrix, rayleigh):
    lower = min(-.1, 2 * rayleigh)
    while inertia(matrix, lower):
        lower *= 2
    upper = 0.
    # Multiple negative eigenvalues can be present (for example at the last
    # attempted Newton update).  The bisection still brackets the lowest one.
    assert inertia(matrix, upper) >= 1
    while upper - lower > 1.e-3:
        middle = (upper + lower) / 2
        if inertia(matrix, middle):
            upper = middle
        else:
            lower = middle
    values, vectors = eigsh(matrix, k=1, sigma=(upper + lower) / 2, tol=1.e-11,
                           v0=np.random.default_rng(23).normal(size=matrix.shape[0]))
    assert lower <= values[0] <= upper
    return values[0], vectors[:, 0]


def element_nodes(eid):
    mesh = Path(__file__).resolve().parents[3] / 'examples/calculix_perforated/inputs/coarse/mesh.inp'
    in_connectivity = False
    for line in mesh.read_text().splitlines():
        if line.startswith('*'):
            in_connectivity = line.startswith('*ELEMENT')
        if in_connectivity and line.startswith(f'{eid},'):
            return np.array([int(field) for field in line.split(',')[1:]])
    raise ValueError(f'Element {eid} not found')
