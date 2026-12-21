"""Check native linear solves and symmetric spectra from the captured systems."""
import struct

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import eigsh, splu


def sparse_matrix(diagonal, lower, indices, columns):
    n = diagonal.size
    triangle = csc_matrix((lower, (indices, columns)), shape=(n, n))
    return triangle + triangle.T + diags(diagonal, format='csc')


def records(path):
    with path.open('rb') as stream:
        while header := stream.read(32):
            increment, cutback, update, n, offdiag, dofs, symmetry, fmt = struct.unpack('<8i', header)
            time, dt, beta, sigma = struct.unpack('<4d', stream.read(32))
            assert symmetry == fmt == 0
            assert beta == .25 and abs(dt - .0009) < 1.e-15 and sigma == 0
            counts = np.fromfile(stream, dtype='<i4', count=n)
            indices = np.fromfile(stream, dtype='<i4', count=offdiag) - 1
            equation = np.fromfile(stream, dtype='<i4', count=n)
            columns = np.repeat(np.arange(n), counts)
            assert columns.size == indices.size == offdiag and np.all(indices > columns)
            ad, au, adb, aub, residual, correction = (
                np.fromfile(stream, dtype='<f8', count=count) for count in (n, offdiag, n, offdiag, n, n)
            )
            rate = beta * dt**2
            effective = sparse_matrix(ad, au, indices, columns) / rate
            stiffness = sparse_matrix(ad - adb, au - aub, indices, columns) / rate
            yield increment, cutback, update, time, effective, stiffness, equation, dofs, residual, correction * rate


def spectrum(matrix, k=4):
    # With the same row/column permutation and no numerical pivoting, the
    # symmetric SuperLU factorization is an LDL^T factorization. Check that
    # relation directly before interpreting the signs of the pivots.
    factor = splu(matrix.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0,
                  options={'SymmetricMode': True})
    assert np.array_equal(factor.perm_r, factor.perm_c)
    pivots = factor.U.diagonal()
    difference = factor.U - diags(pivots) @ factor.L.T
    ldl_error = float(np.abs(difference.data).max(initial=0.) / np.abs(pivots).max())
    assert ldl_error < 1.e-8, ldl_error
    near, vectors = eigsh(matrix, k=k, sigma=0., which='LM', tol=1.e-10,
                         v0=np.random.default_rng(123).normal(size=matrix.shape[0]))
    order = np.argsort(np.abs(near))
    near, vectors = near[order], vectors[:, order]
    maximum = eigsh(matrix, k=1, which='LM', return_eigenvectors=False, tol=1.e-8)[0]
    residual = np.linalg.norm(matrix @ vectors - near * vectors, axis=0)
    assert np.max(residual) < 1.e-6
    result = {'negative_ldl_pivots': int(np.sum(pivots < 0)), 'ldl_error': ldl_error,
              'eigenvalues_closest_to_zero_N_per_mm': near.tolist(),
              'largest_magnitude_eigenvalue_N_per_mm': float(maximum),
              'eigenpair_residual_norm_N_per_mm': residual.tolist(),
              'condition_number_2': float(abs(maximum / near[0]))}
    return result, vectors
