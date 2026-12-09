"""Independent, reusable recovery comparison for archived C3D20R solutions.

No solver is run. Original inputs/results and manuscript figures are never
written. The output directory is explicit, and existing analyses are protected.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE/'postprocess_fields.py'
spec = importlib.util.spec_from_file_location('frozen_c3d20_postprocess', SOURCE)
PP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PP)
FACE = np.array([4, 5, 6, 7, 12, 13, 14, 15])
RING = np.array([4, 12, 5, 13, 6, 14, 7, 15])
EXCLUDED_S = 23.934284


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose_state(mesh, frd, history=None, state='last', target_force=20., tolerance=.001):
    coordinates, frames = PP.read_frd(frd)
    reactions = PP.force_frames(frames, history) if history else None
    if state != 'last' and reactions is None:
        raise ValueError('exact/interpolate selection requires a TOP-reaction history.json')
    if state == 'interpolate':
        candidates = [(i, i+1) for i in range(len(frames)-1)
                      if reactions[i]['force_N'] <= target_force <= reactions[i+1]['force_N']]
        if not candidates:
            raise ValueError('Saved fields do not bracket the target force')
        a, b = min(candidates, key=lambda pair: reactions[pair[1]]['force_N']-reactions[pair[0]]['force_N'])
        alpha = (target_force-reactions[a]['force_N'])/(reactions[b]['force_N']-reactions[a]['force_N'])
        lower, rounding = PP.align_displacements(mesh, coordinates, frames[a])
        upper, other_rounding = PP.align_displacements(mesh, coordinates, frames[b])
        U = (1-alpha)*lower+alpha*upper
        metadata = {'state': 'kinematic_U_interpolant', 'target_force_N': target_force,
                    'bracketing_frames': [reactions[a], reactions[b]], 'upper_weight': alpha,
                    'note': 'Not a newly equilibrated state.'}
        rounding = max(rounding, other_rounding)
    else:
        index = min(range(len(frames)), key=lambda i: abs(reactions[i]['force_N']-target_force)) if state == 'exact' else len(frames)-1
        U, rounding = PP.align_displacements(mesh, coordinates, frames[index])
        metadata = {'state': 'saved_equilibrium', **{k: frames[index][k] for k in ('frame_index', 'time', 'step', 'increment')}}
        if reactions:
            metadata.update(reactions[index])
            metadata['target_force_error_N'] = reactions[index]['force_N']-target_force
            if state == 'exact' and abs(metadata['target_force_error_N']) > tolerance:
                raise ValueError(f'Closest actual reaction differs from target by {metadata["target_force_error_N"]} N')
    metadata['FRD_coordinate_rounding_max_mm'] = rounding
    return U, metadata


def front_geometry(mesh):
    """Eight front-edge chords and an isoparametric virtual face center.

    Each quadratic face becomes eight linear triangular patches. This permits
    the same scalar area-projection/barycentric-sampling algorithm as the
    explicit wedge analysis, while retaining a disclosed different geometry
    discretization. The true quadratic element mask is checked separately.
    """
    vertices = mesh['X'].tolist()
    triangles, owners, front_elements = [], [], []
    N, _ = PP.shape_and_derivatives([0., 0., 1.])
    for e, inds in enumerate(mesh['indices']):
        if np.max(abs(mesh['X'][inds[FACE], 2]-1.75)) > 1.e-8:
            continue
        front_elements.append(e)
        center = len(vertices)
        vertices.append((N@mesh['Xe'][e]).tolist())
        ring = inds[RING]
        for j in range(8):
            triangles.append([center, int(ring[j]), int(ring[(j+1) % 8])])
            owners.append(e)
    if not triangles:
        raise ValueError('No C3D20 front faces at reference z=1.75 mm')
    vertices = np.asarray(vertices)
    triangles = np.asarray(triangles, int)
    xy = vertices[triangles, :2]
    edges_a, edges_b = xy[:, 1]-xy[:, 0], xy[:, 2]-xy[:, 0]
    areas = abs(edges_a[:, 0]*edges_b[:, 1]-edges_a[:, 1]*edges_b[:, 0])/2
    if np.any(areas <= 1.e-13):
        raise ValueError('Degenerate front recovery triangle')
    return {'vertices': vertices, 'triangles': triangles, 'owners': np.array(owners),
            'areas': areas, 'front_elements': np.array(front_elements)}


def cell_stretches(mesh, U):
    ls, center = [], []
    _, dN = PP.shape_and_derivatives([0., 0., 0.])
    for inds, X in zip(mesh['indices'], mesh['Xe']):
        x = X+U[inds]
        F_ls = np.linalg.lstsq(X-X.mean(axis=0), x-x.mean(axis=0), rcond=None)[0].T
        F_center = np.eye(3)+(U[inds].T@dN)@np.linalg.inv(X.T@dN)
        ls.append(np.linalg.svd(F_ls, compute_uv=False)[0])
        center.append(np.linalg.svd(F_center, compute_uv=False)[0])
    return np.asarray(ls), np.asarray(center)


def area_project(surface, cell_values):
    weights = np.zeros(len(surface['vertices']))
    totals = np.zeros_like(weights)
    for k in range(3):
        np.add.at(weights, surface['triangles'][:, k], surface['areas'])
        np.add.at(totals, surface['triangles'][:, k], surface['areas']*cell_values[surface['owners']])
    return np.divide(totals, weights, out=np.full_like(totals, np.nan), where=weights > 0)


def triangle_sample(surface, values, points, true_locations=None):
    xy = surface['vertices'][surface['triangles'], :2]
    minimum, maximum = xy.min(axis=1), xy.max(axis=1)
    output = np.full(len(points), np.nan)
    for i, point in enumerate(points[:, :2]):
        if true_locations is not None and true_locations[i] is None:
            continue
        candidates = np.flatnonzero(np.all((minimum-1.e-9 <= point)&(point <= maximum+1.e-9), axis=1))
        for t in candidates:
            a, b, c = xy[t]
            bc = np.linalg.solve(np.column_stack((b-a, c-a)), point-a)
            bary = np.r_[1-bc.sum(), bc]
            if bary.min() >= -1.e-9 and bary.max() <= 1+1.e-9:
                output[i] = bary@values[surface['triangles'][t]]
                break
    return output


def quadratic_aux_projection(mesh, surface, cell_values, locations):
    """Original audit variant: full-face weights and quadratic scalar sampling.

    This is auxiliary and is not the explicit-style triangle recovery.
    """
    totals, weights = np.zeros(len(mesh['X'])), np.zeros(len(mesh['X']))
    for e in surface['front_elements']:
        inds = mesh['indices'][e]
        xy = mesh['X'][inds[RING], :2]
        area = abs(np.dot(xy[:, 0], np.roll(xy[:, 1], -1))-np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))/2
        totals[inds[FACE]] += area*cell_values[e]
        weights[inds[FACE]] += area
    nodal = np.divide(totals, weights, out=np.full_like(totals, np.nan), where=weights > 0)
    output = np.full(len(locations), np.nan)
    for i, loc in enumerate(locations):
        if loc is not None:
            inds = mesh['indices'][loc['element_index']][FACE]
            output[i] = loc['N'][FACE]@nodal[inds]
    return output


def recover(mesh, U, points, locations=None, surface=None):
    locations = PP.locate_points(mesh, points) if locations is None else locations
    surface = front_geometry(mesh) if surface is None else surface
    ls, center = cell_stretches(mesh, U)
    direct = PP.sample_field(mesh, U, points, locations)
    return {
        'direct_gradient': direct['stretch'],
        'explicit_style_LS_area_triangles': triangle_sample(surface, area_project(surface, ls), points, locations),
        'aux_center_analytic_area_quadratic': quadratic_aux_projection(mesh, surface, center, locations),
        'aux_LS_area_quadratic': quadratic_aux_projection(mesh, surface, ls, locations)
    }, direct, locations


def validations():
    X = (PP.LOCAL+1)/2
    X[:, 2] *= 1.75
    # Curved in-plane midside nodes retain a flat front reference surface.
    X[8:, :2] += np.random.default_rng(7421).normal(0., .006, (12, 2))
    mesh = {'X': X, 'Xe': X[None], 'indices': np.arange(20)[None], 'element_ids': np.array([1])}
    F = np.array([[1.15, .08, 0.], [.02, .92, 0.], [0., 0., 1.03]])
    U = X@F.T-X+np.array([2., -1., .1])
    qs = [[-.4, -.3, 1.], [.2, .1, 1.], [.5, -.1, 1.]]
    points = np.array([PP.shape_and_derivatives(q)[0]@X for q in qs])
    recovered, _, _ = recover(mesh, U, points)
    expected = np.linalg.svd(F, compute_uv=False)[0]
    affine_errors = {k: float(np.max(abs(v-expected))) for k, v in recovered.items()}
    assert all(v < 2.e-13 for v in affine_errors.values())
    toy = {'vertices': np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [-3., 0., 0.], [0., -2., 0.]]),
           'triangles': np.array([[0, 1, 2], [0, 3, 4]]),
           'owners': np.array([0, 1]), 'areas': np.array([1., 3.])}
    projected = area_project(toy, np.array([2., 6.]))
    assert abs(projected[0]-5.) < 1.e-14
    holes = {'vertices': np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                  [3., 0., 0.], [4., 0., 0.], [3., 1., 0.]]),
             'triangles': np.array([[0, 1, 2], [3, 4, 5]])}
    samples = triangle_sample(holes, np.arange(6.)+1, np.array([[.2, .2, 0.], [2., .2, 0.], [3.2, .2, 0.], [5., 0., 0.]]))
    assert np.isfinite(samples[[0, 2]]).all() and np.isnan(samples[[1, 3]]).all()
    return {'affine_curved_C3D20_max_error': affine_errors,
            'unequal_area_shared_node_expected': 5., 'unequal_area_shared_node_actual': float(projected[0]),
            'gap_and_exterior_not_extrapolated': True}


def run(mesh_path, frd, output, history=None, state='last', target_force=20., tolerance=.001, spacing=.05):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Use a new analysis directory: {output}')
    validation = validations()
    mesh = PP.load_mesh(mesh_path)
    U, selected = choose_state(mesh, frd, history, state, target_force, tolerance)
    experiment = list(csv.DictReader(PP.EXPERIMENT.open()))
    s = np.array([float(r['path_position_mm']) for r in experiment])
    target = np.array([float(r['maximum_principal_stretch']) for r in experiment])
    common = ~np.isclose(s, EXCLUDED_S, atol=1.e-7, rtol=0.)
    assert len(s) == 29 and common.sum() == 28
    points = PP.reference_positions(s)
    surface = front_geometry(mesh)
    values, direct, locations = recover(mesh, U, points, surface=surface)
    metrics = {}
    for name, prediction in values.items():
        if not np.isfinite(prediction[common]).all():
            raise ValueError(f'{name} lacks one of the fixed 28 comparison points; do not silently change the mask.')
        delta = prediction[common]-target[common]
        metrics[name] = {'points': 28, 'rmse': float(np.sqrt(np.mean(delta**2))),
                         'mae': float(np.mean(abs(delta))), 'bias': float(np.mean(delta)),
                         'max_abs_error': float(np.max(abs(delta)))}
    _, end = PP.reference_path()
    length = np.linalg.norm(end-PP.reference_path()[0])
    path_s = np.linspace(0., length, int(round(length/spacing))+1)
    path_values, path_direct, path_locations = recover(mesh, U, PP.reference_positions(path_s), surface=surface)
    rows = [{'s_mm': float(pos), 'experiment_stretch': float(target[i]), 'comparison_point': int(common[i]),
             'true_geometry_covered': int(locations[i] is not None), 'J_direct': float(direct['J'][i]),
             **{k: float(v[i]) for k, v in values.items()}} for i, pos in enumerate(s)]
    path_rows = [{'s_mm': float(pos), 'true_geometry_covered': int(path_locations[i] is not None),
                  'J_direct': float(path_direct['J'][i]), **{k: float(v[i]) for k, v in path_values.items()}}
                 for i, pos in enumerate(path_s)]
    top = abs(mesh['X'][:, 1]) < 1.e-7
    report = {'selected_state': selected, 'nodes': len(mesh['X']), 'elements': len(mesh['Xe']),
              'fixed_excluded_s_mm': EXCLUDED_S, 'metrics': metrics,
              'grip_displacement_range_mm': [float(U[top, 1].min()), float(U[top, 1].max())],
              'direct_path_J_range': [float(np.nanmin(path_direct['J'])), float(np.nanmax(path_direct['J']))],
              'methods': {
                  'direct_gradient': 'Exact quadratic displacement gradient at each reference point; largest singular value of 3D F.',
                  'explicit_style_LS_area_triangles': 'One F from centered least squares over all 20 element nodes, then largest stretch, triangle-area projection to front patch vertices and barycentric sampling. Eight triangle patches per quadratic face use a virtual isoparametric face center. Same recovery operations as explicit wedge analysis; element interpolation/geometry discretization differ.',
                  'aux_center_analytic_area_quadratic': 'Auxiliary: analytical center F; full-face area projection onto eight original nodes; quadratic face interpolation.',
                  'aux_LS_area_quadratic': 'Auxiliary: all-node LS F; full-face area projection onto eight original nodes; quadratic face interpolation.'},
              'validation': validation, 'sources': {'script_sha256': sha(__file__), 'original_kinematics_script_sha256': sha(SOURCE),
              'mesh_sha256': sha(mesh['path']), 'frd_sha256': sha(frd), 'history_sha256': sha(history) if history else None},
              'interpretation': 'Recovery variants do not change the FE solution. No material fitting, path shift, experimental mask selection, or extrapolation through holes is performed.'}
    output.mkdir(parents=True)
    save_csv(output/'experimental_points.csv', rows)
    save_csv(output/'path.csv', path_rows)
    (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--mesh', type=Path)
    parser.add_argument('--frd', type=Path)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--state', choices=['last', 'exact', 'interpolate'], default='last')
    parser.add_argument('--target-force', type=float, default=20.)
    parser.add_argument('--force-tolerance', type=float, default=.001)
    parser.add_argument('--spacing', type=float, default=.05)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(validations(), indent=2))
    else:
        if any(value is None for value in (args.mesh, args.frd, args.output)):
            parser.error('--mesh, --frd and --output are required')
        print(json.dumps(run(args.mesh, args.frd, args.output, args.history, args.state,
                             args.target_force, args.force_tolerance, args.spacing), indent=2))
