"""Analyze matched Radioss/CalculiX six-node wedge dynamic solutions.

Direct recovery differentiates C3D6 displacement interpolation at each material
point. The separately named LS/area recovery duplicates the original explicit
reporting operations, without changing the FE solution. The 28-point mask is
frozen. Native C3D6 stiffness AND mass use the same two-point wedge quadrature
(one triangle-centroid point times two thickness points); a six-point exact
linear-wedge mass must not silently replace the native underintegrated mass.

All writes are confined to the explicitly supplied analysis output directory.
Existing input, solver, manuscript and figure files are never modified.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


DYNAMIC = module('matched_original_dynamic', HERE/'support/postprocess_dynamic.py')
BASE = DYNAMIC.PP
REC = DYNAMIC.REC
RHO = DYNAMIC.RHO
EXCLUDED_S = REC.EXCLUDED_S
LOCAL = np.array([[0., 0., -1.], [1., 0., -1.], [0., 1., -1.],
                  [0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
load_mesh = BASE.load_mesh
read_frd = BASE.read_frd
align_displacements = BASE.align_displacements
reference_path = BASE.reference_path
reference_positions = BASE.reference_positions
save_json = DYNAMIC.save_json
save_csv = DYNAMIC.save_csv


def shape_and_derivatives(q):
    """CalculiX shape6w order: r,s>=0, r+s<=1, -1<=t<=1."""
    r, s, t = np.asarray(q, float)
    tri = np.array([1-r-s, r, s])
    dt = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    N = np.r_[.5*(1-t)*tri, .5*(1+t)*tri]
    dN = np.empty((6, 3))
    dN[:3, :2] = .5*(1-t)*dt
    dN[3:, :2] = .5*(1+t)*dt
    dN[:3, 2] = -.5*tri
    dN[3:, 2] = .5*tri
    return N, dN


def inverse_map(Xe, target):
    q = np.array([1/3, 1/3, 0.])
    for _ in range(20):
        N, dN = shape_and_derivatives(q)
        residual = N@Xe-target
        if np.linalg.norm(residual) < 1.e-10:
            break
        try:
            q -= np.linalg.solve(Xe.T@dN, residual)
        except np.linalg.LinAlgError:
            return None
        if np.max(abs(q)) > 5:
            return None
    N, dN = shape_and_derivatives(q)
    residual = float(np.linalg.norm(N@Xe-target))
    if residual > 2.e-7 or min(q[0], q[1], 1-q[0]-q[1]) < -2.e-7 or abs(q[2]) > 1+2.e-7:
        return None
    return q, N, dN, residual


def locate_points(mesh, points):
    minimum = mesh['Xe'].min(axis=1)
    maximum = mesh['Xe'].max(axis=1)
    result = []
    for point in points:
        candidates = np.flatnonzero(np.all((minimum-2.e-7 <= point)&(point <= maximum+2.e-7), axis=1))
        found = []
        for e in candidates:
            inverse = inverse_map(mesh['Xe'][e], point)
            if inverse is not None:
                q, N, dN, residual = inverse
                margin = min(q[0], q[1], 1-q[0]-q[1])
                found.append((-margin, int(mesh['element_ids'][e]), e, q, N, dN, residual))
        if not found:
            result.append(None)
            continue
        _, _, e, q, N, dN, residual = min(found, key=lambda item: (item[0], item[1]))
        result.append({'element_index': int(e), 'element_id': int(mesh['element_ids'][e]),
                       'q': q, 'N': N, 'dN': dN, 'residual_mm': residual,
                       'containing_elements': len(found)})
    return result


def sample_field(mesh, U, points, locations=None):
    if locations is None:
        locations = locate_points(mesh, points)
    count = len(points)
    stretch, jac = np.full(count, np.nan), np.full(count, np.nan)
    current, Fs = np.full((count, 3), np.nan), np.full((count, 3, 3), np.nan)
    for i, loc in enumerate(locations):
        if loc is None:
            continue
        e, dN = loc['element_index'], loc['dN']
        u = U[mesh['indices'][e]]
        F = np.eye(3)+(u.T@dN)@np.linalg.inv(mesh['Xe'][e].T@dN)
        jac[i] = np.linalg.det(F)
        if jac[i] <= 0:
            raise ValueError(f'Nonpositive surface J at point {i}, element {loc["element_id"]}')
        stretch[i] = np.linalg.svd(F, compute_uv=False)[0]
        current[i], Fs[i] = loc['N']@(mesh['Xe'][e]+u), F
    return {'stretch': stretch, 'J': jac, 'current': current, 'F': Fs, 'locations': locations}


def front_geometry(mesh):
    triangles, owners = [], []
    for e, indices in enumerate(mesh['indices']):
        for local_face in ([0, 1, 2], [3, 4, 5]):
            face = indices[local_face]
            if np.max(abs(mesh['X'][face, 2]-1.75)) < 1.e-8:
                triangles.append(face)
                owners.append(e)
    if not triangles:
        raise ValueError('No C3D6 front triangular faces at z=1.75 mm')
    triangles = np.array(triangles, int)
    xy = mesh['X'][triangles, :2]
    edge1, edge2 = xy[:, 1]-xy[:, 0], xy[:, 2]-xy[:, 0]
    areas = abs(edge1[:, 0]*edge2[:, 1]-edge1[:, 1]*edge2[:, 0])/2
    if np.any(areas < 1.e-13):
        raise ValueError('Degenerate front triangle')
    return {'vertices': mesh['X'], 'triangles': triangles, 'owners': np.array(owners),
            'areas': areas, 'front_elements': np.array(owners)}


def cell_stretches(mesh, U):
    """Exactly the all-six-node centered LS operation of explicit postprocess.py."""
    values = []
    for indices, X in zip(mesh['indices'], mesh['Xe']):
        current = X+U[indices]
        F = np.linalg.lstsq(X-X.mean(axis=0), current-current.mean(axis=0), rcond=None)[0].T
        values.append(np.linalg.svd(F, compute_uv=False)[0])
    return np.array(values)


def recover(mesh, U, points, locations=None, surface=None):
    if locations is None:
        locations = locate_points(mesh, points)
    if surface is None:
        surface = front_geometry(mesh)
    direct = sample_field(mesh, U, points, locations)
    projected = REC.area_project(surface, cell_stretches(mesh, U))
    return {'direct_gradient': direct['stretch'],
            'explicit_style_LS_area_triangles': REC.triangle_sample(surface, projected, points, locations)}, direct, locations


def gauss_geometry(mesh, rule='native2'):
    if rule == 'native2':
        points = np.array([[1/3, 1/3, -1/np.sqrt(3)], [1/3, 1/3, 1/np.sqrt(3)]])
        weights = np.full(2, .5)
    elif rule == 'exact_mass6':
        # Diagnostic only: triangle degree-two rule times two thickness points.
        points = np.array([[r, s, t] for t in (-1/np.sqrt(3), 1/np.sqrt(3))
                           for r, s in ((1/6, 1/6), (2/3, 1/6), (1/6, 2/3))])
        weights = np.full(6, 1/6)
    else:
        raise ValueError(rule)
    N, dN = map(np.array, zip(*(shape_and_derivatives(q) for q in points)))
    jac = np.einsum('eai,gaj->egij', mesh['Xe'], dN)
    det = np.linalg.det(jac)
    if np.any(det <= 0):
        raise ValueError('Nonpositive reference C3D6 Gauss Jacobian')
    gradients = np.einsum('gaj,egji->egai', dN, np.linalg.inv(jac))
    return {'N': N, 'gradients': gradients, 'weights': det*weights, 'order': rule}


def precompute(mesh):
    geo = gauss_geometry(mesh)
    boundary = {name: np.isclose(mesh['X'][:, 1], y, atol=1.e-7, rtol=0.)
                for name, y in (('top', 0.), ('bottom', -82.5))}
    set_path = mesh['path'].parent/'node_sets.json'
    if set_path.exists():
        sets = json.loads(set_path.read_text())
        for name in boundary:
            boundary[name] = np.isin(mesh['node_ids'], sets[name.upper()])
    if not all(mask.any() for mask in boundary.values()):
        raise ValueError('Missing grip nodes')
    rows = {}
    for name, mask in boundary.items():
        trial = np.einsum('ea,ga->eg', mask[mesh['indices']], geo['N'])
        local = RHO*np.einsum('eg,gb,eg->eb', trial, geo['N'], geo['weights'])
        row = np.zeros(len(mesh['X']))
        np.add.at(row, mesh['indices'], local)
        rows[name] = row
    local = RHO*np.einsum('ga,eg->ea', geo['N'], geo['weights'])
    mass = np.zeros(len(mesh['X']))
    np.add.at(mass, mesh['indices'], local)
    return {'stiffness': geo, 'mass': geo, 'boundary': boundary,
            'boundary_mass_rows': rows, 'nodal_mass': mass,
            'reference_volume_mm3': float(geo['weights'].sum()), 'total_mass_tonne': float(mass.sum())}


def path_recovery(mesh, U):
    experiment = list(csv.DictReader(BASE.EXPERIMENT.open()))
    s = np.array([float(row['path_position_mm']) for row in experiment])
    target = np.array([float(row['maximum_principal_stretch']) for row in experiment])
    mask = ~np.isclose(s, EXCLUDED_S, atol=1.e-7, rtol=0.)
    if len(s) != 29 or mask.sum() != 28:
        raise ValueError('Frozen experimental mask changed')
    surface = front_geometry(mesh)
    values, direct, locations = recover(mesh, U, reference_positions(s), surface=surface)
    metrics = {}
    for name, prediction in values.items():
        if not np.isfinite(prediction[mask]).all():
            raise ValueError(f'{name} lacks a fixed comparison point')
        error = prediction[mask]-target[mask]
        metrics[name] = {'points': int(mask.sum()), 'rmse': float(np.sqrt(np.mean(error**2))),
                         'mae': float(abs(error).mean()), 'max_abs_error': float(abs(error).max()),
                         'bias': float(error.mean())}
    start, end = reference_path()
    length = np.linalg.norm(end-start)
    path_s = np.linspace(0., length, int(round(length/.05))+1)
    path_values, field, path_locations = recover(mesh, U, reference_positions(path_s), surface=surface)
    points = [{'s_mm': float(pos), 'experiment_stretch': float(target[i]),
               'comparison_point': int(mask[i]), 'true_geometry_covered': int(locations[i] is not None),
               'J_direct': float(direct['J'][i]), **{name: float(value[i]) for name, value in values.items()}}
              for i, pos in enumerate(s)]
    rows = [{'s_mm': float(pos), 'true_geometry_covered': int(path_locations[i] is not None),
             'J_direct': float(field['J'][i]), **{name: float(value[i]) for name, value in path_values.items()}}
            for i, pos in enumerate(path_s)]
    return rows, points, metrics, {'J_min': float(np.nanmin(field['J'])), 'J_max': float(np.nanmax(field['J']))}


def validations():
    # A skewed straight wedge tests physical-coordinate inverse mapping and F,
    # including shear, rotation and all three displacement components.
    X = LOCAL.copy()
    X[:, 0] += .2*X[:, 1]+.1*X[:, 2]
    X[:, 1] *= 1.7
    X[:, 2] = .875*(X[:, 2]+1)
    mesh = {'X': X, 'Xe': X[None], 'indices': np.arange(6)[None], 'element_ids': np.array([1])}
    F = np.array([[1.15, .08, .025], [.02, .92, -.03], [.01, .04, 1.03]])
    U = X@F.T-X+np.array([2., -1., .1])
    qs = np.array([[.1, .2, 1.], [.2, .3, 1.], [.5, .2, 1.]])
    points = np.array([shape_and_derivatives(q)[0]@X for q in qs])
    recovered, direct, locations = recover(mesh, U, points)
    expected = np.linalg.svd(F, compute_uv=False)[0]
    errors = {key: float(np.max(abs(value-expected))) for key, value in recovered.items()}
    if any(value > 1.e-12 for value in errors.values()):
        raise AssertionError(errors)
    f_error = float(np.max(abs(direct['F']-F)))
    if f_error > 1.e-12:
        raise AssertionError(f_error)
    native, exact = gauss_geometry(mesh), gauss_geometry(mesh, 'exact_mass6')
    expected_volume = .5*1.7*1.75
    if max(abs(native['weights'].sum()-expected_volume), abs(exact['weights'].sum()-expected_volume)) > 1.e-12:
        raise AssertionError('Quadrature/volume check failed')
    invalid = locate_points(mesh, np.array([shape_and_derivatives([.8, .8, 1.])[0]@X]))
    if invalid != [None]:
        raise AssertionError('Exterior triangle point was extrapolated')
    return {'affine_stretch_max_abs_errors': errors, 'affine_F_max_abs_error': f_error,
            'inverse_map_max_residual_mm': max(loc['residual_mm'] for loc in locations),
            'native2_volume_mm3': float(native['weights'].sum()), 'analytic_volume_mm3': expected_volume,
            'exterior_point_not_extrapolated': True}


def analyze_run(run, mesh_path, model, output, state_file=None, target_force=20.,
                energy_case='laurent'):
    validation = validations()
    # Reuse only generic history/state parsing and time-domain bookkeeping;
    # inject all mesh-specific operations into this private imported module.
    DYNAMIC.PP = SimpleNamespace(load_mesh=load_mesh, read_frd=read_frd,
                                 align_displacements=align_displacements)
    DYNAMIC.precompute = precompute
    DYNAMIC.path_recovery = path_recovery
    report = DYNAMIC.analyze_run(run, mesh_path, model, output, state_file, target_force, energy_case)
    report['element_type'] = 'C3D6'
    report['element_interpolation'] = 'Six-node first-order isoparametric wedge; exact imported Radioss node coordinates and topology.'
    report['quadrature'] = 'Native CalculiX two-point wedge rule (one triangle centroid x two thickness points), for constitutive/stiffness and consistent mass alike.'
    if report['momentum_balance']:
        report['momentum_balance']['mass_integration'] = report['quadrature']+' No diagonal lumping.'
    report['energy']['strain_energy_source'] = 'Independent frozen energy W integration at native two material points.'
    report['energy']['kinetic_energy_source'] = 'Native two-point consistent-mass integration of accepted velocity.' if state_file else None
    if report['state_selection'] is not None:
        report['state_selection']['field_interpolation'] = 'Interpolate nodal U between first force-crossing accepted states; then differentiate C3D6 interpolation and/or apply separately named LS/area recovery.'
    report['recovery_methods'] = {
        'direct_gradient': 'Exact C3D6 displacement gradient at each reference-path point; largest singular value of full 3D F. Surface gradients can vary within one linear wedge.',
        'explicit_style_LS_area_triangles': 'One centered all-six-node least-squares F per wedge, largest stretch, reference front-triangle area-weighted projection to original front nodes, then barycentric path sampling; identical operations and surface topology to the original Radioss recovery.'}
    report['fixed_excluded_s_mm'] = EXCLUDED_S
    report['validation'] = validation
    report['sources']['dynamic_bookkeeping_script_sha256'] = report['sources']['script_sha256']
    report['sources']['script_sha256'] = DYNAMIC.sha(__file__)
    save_json(Path(output)/'summary.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--mesh', type=Path)
    parser.add_argument('--model', choices=['SR', 'NN8', 'NN4x2'], default='SR')
    parser.add_argument('--energy', choices=('laurent', 'pysr'), default='laurent')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--states', type=Path)
    parser.add_argument('--target-force', type=float, default=20.)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(validations(), indent=2))
    else:
        if any(value is None for value in (args.run, args.mesh, args.output)):
            parser.error('--run, --mesh and --output are required')
        print(json.dumps(analyze_run(args.run, args.mesh, args.model, args.output,
                                    args.states, args.target_force, args.energy), indent=2))
