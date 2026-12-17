"""Time-domain and fixed-path analysis of the new implicit-dynamic study.

The frozen energy, reference path and experimental mask are never fitted here.
RF is CalculiX's internal nodal force; a boundary-row consistent-mass term is
added when unrounded accepted-state accelerations are available.  A 20 N
crossing interpolant is not described as a saved equilibrium.
"""
from __future__ import annotations

import argparse
import csv
from functools import cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
K = 33.209451430092209
RHO = 1.1e-9


def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


REC = module('dynamic_frozen_recovery', HERE/'postprocess_recovery.py')
PP = REC.PP


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def save_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gauss_geometry(mesh, order):
    x, w = np.polynomial.legendre.leggauss(order)
    points = np.array([[a, b, c] for a in x for b in x for c in x])
    weights = np.array([a*b*c for a in w for b in w for c in w])
    ns, ds = zip(*(PP.shape_and_derivatives(q) for q in points))
    N, dN = np.array(ns), np.array(ds)
    jac = np.einsum('eai,gaj->egij', mesh['Xe'], dN)
    det = np.linalg.det(jac)
    if np.any(det <= 0):
        raise ValueError('Reference element has a nonpositive sampled Jacobian')
    gradients = np.einsum('gaj,egji->egai', dN, np.linalg.inv(jac))
    return {'N': N, 'gradients': gradients, 'weights': det*weights, 'order': order}


def precompute(mesh):
    """8-point constitutive quadrature and native 27-point consistent mass."""
    stiffness, mass = gauss_geometry(mesh, 2), gauss_geometry(mesh, 3)
    boundary = {'top': np.isclose(mesh['X'][:, 1], 0., atol=1e-7, rtol=0.),
                'bottom': np.isclose(mesh['X'][:, 1], -82.5, atol=1e-7, rtol=0.)}
    sets_path = mesh['path'].parent/'node_sets.json'
    if sets_path.exists():
        sets = json.loads(sets_path.read_text())
        for name in boundary:
            boundary[name] = np.isin(mesh['node_ids'], sets[name.upper()])
    if not all(mask.any() for mask in boundary.values()):
        raise ValueError('Missing top/bottom grip nodes')
    boundary_rows = {}
    for name, mask in boundary.items():
        trial = np.einsum('ea,ga->eg', mask[mesh['indices']], mass['N'])
        local = RHO*np.einsum('eg,gb,eg->eb', trial, mass['N'], mass['weights'])
        global_ = np.zeros(len(mesh['X']))
        np.add.at(global_, mesh['indices'], local)
        boundary_rows[name] = global_
    local = RHO*np.einsum('ga,eg->ea', mass['N'], mass['weights'])
    nodal_mass = np.zeros(len(mesh['X']))
    np.add.at(nodal_mass, mesh['indices'], local)
    return {'stiffness': stiffness, 'mass': mass, 'boundary': boundary,
            'boundary_mass_rows': boundary_rows, 'nodal_mass': nodal_mass,
            'reference_volume_mm3': float(mass['weights'].sum()),
            'total_mass_tonne': float(nodal_mass.sum())}


def nn_energy_and_gradient(name, values):
    data = json.loads((ROOT/f'examples/neural_timing/{name}.json').read_text())
    def forward(z, derivative=False):
        grad = np.broadcast_to(np.eye(2), (*z.shape[:-1], 2, 2)).copy() if derivative else None
        for i, layer in enumerate(data['layers']):
            weight, bias = np.array(layer['weight']), np.array(layer['bias'])
            z = z@weight.T+bias
            if derivative:
                grad = np.einsum('oi,...ij->...oj', weight, grad)
            if i < len(data['layers'])-1:
                linear = z > 20
                if derivative:
                    logistic = np.exp(-np.logaddexp(0., -z))
                    grad *= np.where(linear, 1., logistic)[..., None]
                z = np.where(linear, z, np.logaddexp(0., z))
        return z[..., 0], grad[..., 0, :] if derivative else None
    energy, gradient = forward(values, True)
    reference, _ = forward(np.array([3., 3.]))
    return energy-reference, gradient[..., 0], gradient[..., 1]


@cache
def primary_coefficients():
    model = json.loads((ROOT / 'src/calculix/pysr_primary.json').read_text(encoding='utf-8'))
    return (float(model['coefficient_I1_squared_MPa']),
            float(model['coefficient_I1_squared_over_I2_fourth_MPa']))


def constitutive(model, F, energy_case='laurent'):
    C = np.einsum('...ji,...jk->...ik', F, F)
    jac = np.linalg.det(F)
    if np.any(jac <= 0):
        raise ValueError('Nonpositive deformation Jacobian at a constitutive sample')
    inverse = np.linalg.inv(C)
    i1 = np.trace(C, axis1=-2, axis2=-1)
    i2 = .5*(i1*i1-np.einsum('...ij,...ji->...', C, C))
    x, y = i1*jac**(-2/3), i2*jac**(-4/3)
    quadratic = energy_case == 'pysr'
    if model == 'SR' and quadratic:
        a, b = primary_coefficients()
        energy = a*(x*x-9)+b*(x*x/y**4-1/9)
        wx, wy = 2*x*(a+b/y**4), -4*b*x*x/y**5
    elif model == 'SR':
        a, b = .01679225654297866, 1.1407400035997406
        energy = a*(x*x-9)-b*(x/y**3-1/9)
        wx, wy = 2*a*x-b/y**3, 3*b*x/y**4
    else:
        energy, wx, wy = nn_energy_and_gradient(model, np.stack((x, y), axis=-1))
    if quadratic:
        energy += K*(jac-1)**2/2
        volume_stress = K*jac*(jac-1)
    else:
        energy += K*(jac-1-np.log(jac))
        volume_stress = K*(jac-1)
    identity = np.eye(3)
    S = 2*(wx*jac**(-2/3))[..., None, None]*(identity-i1[..., None, None]*inverse/3)
    S += 2*(wy*jac**(-4/3))[..., None, None]*(i1[..., None, None]*identity-C-2*i2[..., None, None]*inverse/3)
    S += volume_stress[..., None, None]*inverse
    return energy, np.einsum('...ij,...jk->...ik', F, S), jac


def integrated_state(mesh, cache, U, V=None, A=None, model='SR', energy_case='laurent'):
    geo = cache['stiffness']
    Ue = U[mesh['indices']]
    F = np.eye(3)+np.einsum('eai,egaj->egij', Ue, geo['gradients'])
    energy, P, jac = constitutive(model, F, energy_case)
    local = np.einsum('egij,egaj,eg->eai', P, geo['gradients'], geo['weights'])
    result = {'strain_energy_Nmm': float(np.sum(energy*geo['weights'])),
              'J_gauss_min': float(jac.min()), 'J_gauss_max': float(jac.max())}
    for name, mask in cache['boundary'].items():
        result[f'independent_internal_{name}_force_N'] = float(np.sum(local[mask[mesh['indices']]], axis=0)[1])
    if V is not None:
        mass = cache['mass']
        velocities = np.einsum('ga,eai->egi', mass['N'], V[mesh['indices']])
        result['kinetic_energy_Nmm'] = float(.5*RHO*np.sum(mass['weights']*np.sum(velocities**2, axis=-1)))
        result['momentum_y_Ns'] = float(cache['nodal_mass']@V[:, 1])
    if A is not None:
        for name, row in cache['boundary_mass_rows'].items():
            result[f'boundary_inertia_{name}_N'] = float(row@A[:, 1])
        result['momentum_rate_y_N'] = float(cache['nodal_mass']@A[:, 1])
        # The native calcresidual assembles acceleration only at active
        # nactdof entries and multiplies the condensed M_ff. Isolate the
        # omitted full-mass M_fb*a_b coupling before interpreting closure.
        fixed = cache['boundary']['top']|cache['boundary']['bottom']
        prescribed_acceleration = np.where(fixed, A[:, 1], 0.)
        free_mass_rows = cache['nodal_mass']-cache['boundary_mass_rows']['top']-cache['boundary_mass_rows']['bottom']
        result['prescribed_acceleration_free_mass_coupling_y_N'] = float(free_mass_rows@prescribed_acceleration)
    return result


def read_dat_series(run):
    # The DATA header's "force" is the internal-node force fn printed by
    # CalculiX, not a complete constraint reaction including inertia.
    blocks = []
    number = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?'
    lines = (Path(run)/'job.dat').read_text().splitlines()
    for i, line in enumerate(lines):
        match = re.search(r'for set\s+(\S+)\s+and time\s+('+number+r')', line, re.I)
        if not match:
            continue
        kind = 'force' if 'force' in line.lower() else 'displacement' if 'displacement' in line.lower() else None
        if kind is None:
            continue
        values = []
        for data in lines[i+1:]:
            numbers = re.findall(number, data)
            if not numbers:
                if values:
                    break
                continue
            if re.search(r'[A-CF-Za-cf-z]', data):
                break
            values.append([float(n.replace('D', 'E').replace('d', 'e')) for n in numbers])
        blocks.append({'kind': kind, 'set': match[1], 'time': float(match[2]), 'data': values})
    def series(kind, name, component=1):
        chosen = [b for b in blocks if b['kind'] == kind and b['set'].upper() == name]
        return {b['time']: float(b['data'][0][component]) for b in chosen}
    result = {'top_force': series('force', 'TOP'), 'bottom_force': series('force', 'BOTTOM'),
              'monitor_uy': series('displacement', 'MONITOR', 2)}
    if not result['top_force']:
        raise ValueError('No TOP internal-force history')
    return result


def lookup_time(series, time):
    times = np.array(list(series))
    index = int(np.argmin(abs(times-time)))
    if abs(times[index]-time) > 3e-7:
        raise ValueError(f'No matching history time for {time}')
    return series[float(times[index])]


def load_states(path, mesh):
    """Unrounded output-only accepted-state snapshot, or NPZ interchange."""
    if path is None:
        return None
    path = Path(path)
    if path.suffix == '.bin':
        with path.open('rb') as stream:
            if stream.read(8) != b'DYNST01\0':
                raise ValueError('Unexpected accepted-state binary magic')
            nk, mt = np.frombuffer(stream.read(16), dtype='<u8')
        nk, mt = int(nk), int(mt)
        columns = 2+3*nk*mt
        payload = path.stat().st_size-24
        if payload % (8*columns):
            raise ValueError('Incomplete accepted-state binary record')
        data = np.memmap(path, dtype='<f8', mode='r', offset=24,
                         shape=(payload//(8*columns), columns))
        indices = mesh['node_ids']-1
        if indices.max() >= nk or mt < 4:
            raise ValueError('Binary node/DOF count does not cover reference mesh')
        arrays = [data[:, 2+j*nk*mt:2+(j+1)*nk*mt].reshape((-1, nk, mt))[:, indices, 1:4]
                  for j in range(3)]
        return {'time': data[:, 0], 'U': arrays[0], 'V': arrays[1], 'A': arrays[2]}
    with np.load(path) as data:
        ids = data['node_ids']
        lookup = {int(node): i for i, node in enumerate(ids)}
        indices = np.array([lookup[int(node)] for node in mesh['node_ids']])
        return {'time': data['time_s'], 'U': data['U'][:, indices],
                'V': data['V'][:, indices], 'A': data['A'][:, indices]}


def path_recovery(mesh, U):
    experiment = list(csv.DictReader(PP.EXPERIMENT.open()))
    s = np.array([float(r['path_position_mm']) for r in experiment])
    target = np.array([float(r['maximum_principal_stretch']) for r in experiment])
    mask = ~np.isclose(s, REC.EXCLUDED_S, atol=1e-7, rtol=0.)
    if len(s) != 29 or mask.sum() != 28:
        raise ValueError('Frozen experiment or mask changed')
    surface = REC.front_geometry(mesh)
    values, direct, locations = REC.recover(mesh, U, PP.reference_positions(s), surface=surface)
    methods = ('direct_gradient', 'explicit_style_LS_area_triangles')
    metrics = {}
    for name in methods:
        if not np.isfinite(values[name][mask]).all():
            raise ValueError('One of the fixed comparison points is uncovered')
        error = values[name][mask]-target[mask]
        metrics[name] = {'points': int(mask.sum()), 'rmse': float(np.sqrt(np.mean(error**2))),
                         'mae': float(abs(error).mean()), 'max_abs_error': float(abs(error).max()),
                         'bias': float(error.mean())}
    length = np.linalg.norm(PP.reference_path()[1]-PP.reference_path()[0])
    path_s = np.linspace(0., length, int(round(length/.05))+1)
    path_values, field, path_locations = REC.recover(mesh, U, PP.reference_positions(path_s), surface=surface)
    points = [{'s_mm': float(pos), 'experiment_stretch': float(target[i]), 'comparison_point': int(mask[i]),
               'true_geometry_covered': int(locations[i] is not None),
               **{name: float(values[name][i]) for name in methods}} for i, pos in enumerate(s)]
    rows = [{'s_mm': float(pos), 'true_geometry_covered': int(path_locations[i] is not None),
             **{name: float(path_values[name][i]) for name in methods}} for i, pos in enumerate(path_s)]
    return rows, points, metrics, {'J_min': float(np.nanmin(field['J'])), 'J_max': float(np.nanmax(field['J']))}


def analyze_run(run, mesh_path, model, output, state_file=None, target_force=20.,
                energy_case='laurent'):
    run, output = Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mesh = PP.load_mesh(mesh_path)
    cache = precompute(mesh)
    series = read_dat_series(run)
    exact = load_states(state_file, mesh)
    if exact is None:
        coords, frames = PP.read_frd(run/'job.frd')
        times = np.array([frame['time'] for frame in frames])
        displacements = np.array([PP.align_displacements(mesh, coords, frame)[0] for frame in frames])
        V, A = None, None
    else:
        times, displacements, V, A = exact['time'], exact['U'], exact['V'], exact['A']
    history = []
    for i, (time, U) in enumerate(zip(times, displacements)):
        top = lookup_time(series['top_force'], time)
        bottom = lookup_time(series['bottom_force'], time) if series['bottom_force'] else None
        integrated = integrated_state(mesh, cache, U, None if V is None else V[i],
                                      None if A is None else A[i], model, energy_case)
        row = {'time_s': float(time), 'grip_displacement_mm': float(U[cache['boundary']['top'], 1].mean()),
               'internal_top_force_N': top, 'internal_bottom_force_N': bottom, **integrated}
        if A is not None:
            row['total_top_constraint_force_N'] = top+row['boundary_inertia_top_N']
            row['total_bottom_constraint_force_N'] = bottom+row['boundary_inertia_bottom_N'] if bottom is not None else None
            if bottom is not None:
                row['global_momentum_balance_residual_N'] = row['total_top_constraint_force_N']+row['total_bottom_constraint_force_N']-row['momentum_rate_y_N']
                row['solver_mass_condensation_corrected_balance_residual_N'] = row['global_momentum_balance_residual_N']+row['prescribed_acceleration_free_mass_coupling_y_N']
        history.append(row)
    # At the undeformed/rest reference state all loads, energies and momenta
    # vanish. The first nonzero step is handled by the same trapezoidal work
    # rule as all later steps, without using the solver's USER energy output.
    initial = {key: (None if value is None else 0.) for key, value in history[0].items()}
    initial['J_gauss_min'] = initial['J_gauss_max'] = 1.
    if history[0]['time_s'] > 0:
        history.insert(0, initial)
    force_key = 'total_top_constraint_force_N' if A is not None else 'internal_top_force_N'
    forces = np.array([row[force_key] for row in history])
    work = 0.
    for i, row in enumerate(history):
        if i:
            previous = history[i-1]
            work += .5*(row[force_key]+previous[force_key])*(row['grip_displacement_mm']-previous['grip_displacement_mm'])
        row['external_work_Nmm'] = float(work)
        if V is not None:
            row['energy_balance_residual_Nmm'] = row['strain_energy_Nmm']+row['kinetic_energy_Nmm']-work
    # The zero initial row belongs in histories, but not in the accepted-state
    # arrays. Convert a force-crossing history index back to those arrays.
    prefix = len(history)-len(displacements)
    candidates = np.flatnonzero((forces[:-1] <= target_force)&(forces[1:] >= target_force))
    if not len(candidates):
        crossing, metrics, jrange = None, None, None
    else:
        ah = int(candidates[0]); bh = ah+1
        a, b = ah-prefix, bh-prefix
        if a < 0:
            raise ValueError('20 N crossing unexpectedly occurs in the initial increment')
        alpha = (target_force-forces[ah])/(forces[bh]-forces[ah])
        U = (1-alpha)*displacements[a]+alpha*displacements[b]
        crossing = {'type': 'time-domain kinematic interpolation between accepted dynamic states',
                    'force_definition': force_key, 'target_force_N': target_force,
                    'force_description': 'Independently reconstructed moving-grip force: printed internal RF plus full-mass boundary-row acceleration term; not a directly output native constraint reaction.',
                    'bracket_time_s': [float(times[a]), float(times[b])],
                    'bracket_force_N': [float(forces[ah]), float(forces[bh])],
                    'upper_weight': float(alpha), 'time_s': float((1-alpha)*times[a]+alpha*times[b]),
                    'grip_displacement_mm': float(U[cache['boundary']['top'], 1].mean()),
                    'note': 'Not a saved static equilibrium or an independently solved exact-force dynamic state.'}
        rows, points, metrics, jrange = path_recovery(mesh, U)
        save_csv(output/'path.csv', rows)
        save_csv(output/'experimental_points.csv', points)
        np.savez_compressed(output/'selected_state.npz', U=U, node_ids=mesh['node_ids'])
    save_csv(output/'history.csv', history)
    balance = {}
    if A is not None:
        balance = {'max_abs_global_momentum_balance_residual_N': float(max(abs(row.get('global_momentum_balance_residual_N', 0.)) for row in history)),
                   'max_abs_top_boundary_inertia_N': float(max(abs(row['boundary_inertia_top_N']) for row in history)),
                   'max_abs_prescribed_acceleration_free_mass_coupling_N': float(max(abs(row['prescribed_acceleration_free_mass_coupling_y_N']) for row in history)),
                   'max_abs_solver_mass_condensation_corrected_balance_residual_N': float(max(abs(row.get('solver_mass_condensation_corrected_balance_residual_N', 0.)) for row in history)),
                   'velocity_and_acceleration_source': 'double-precision output-only accepted-state replay',
                   'mass_integration': '27-point reference consistent mass, no diagonal lumping',
                   'interpretation': 'The full-mass reconstruction is independent of native printed RF. Native calcresidual uses active free accelerations with the condensed M_ff and omits M_fb*a_b; this separately quantified coupling contributes to full-mass global momentum imbalance. Remaining corrected imbalance includes finite Newton stopping and printed-force rounding.'}
    internal_delta = np.array([row['independent_internal_top_force_N']-row['internal_top_force_N'] for row in history])
    report = {'tag': run.name, 'model': model, 'energy_case': energy_case,
              'elements': len(mesh['Xe']), 'nodes': len(mesh['X']),
              'state_selection': crossing, 'metrics': metrics, 'direct_path_J_range': jrange,
              'force_definition': force_key,
              'force_description': 'Independently reconstructed moving-grip force: printed internal RF plus full-mass boundary-row acceleration term. Native prescribed-motion mass condensation is separately audited; this is not a directly output solver reaction.',
              'momentum_balance': balance, 'reference_volume_mm3': cache['reference_volume_mm3'],
              'mass_tonne': cache['total_mass_tonne'],
              'independent_internal_top_force_max_abs_delta_N': float(abs(internal_delta).max()),
              'final_time_s': float(times[-1]), 'final_grip_displacement_mm': history[-1]['grip_displacement_mm'],
              'final_force_N': history[-1][force_key],
              'sampled_J_range': [float(min(row['J_gauss_min'] for row in history)), float(max(row['J_gauss_max'] for row in history))],
              'energy': {'strain_energy_source': 'Independent direct energy W integration at native eight material Gauss points',
                         'kinetic_energy_source': '27-point consistent-mass integration of accepted nodal velocity' if V is not None else None,
                         'final_strain_energy_Nmm': history[-1]['strain_energy_Nmm'],
                         'max_kinetic_energy_Nmm': float(max(row['kinetic_energy_Nmm'] for row in history)) if V is not None else None,
                         'final_external_work_Nmm': float(work),
                         'max_abs_energy_balance_residual_Nmm': float(max(abs(row['energy_balance_residual_Nmm']) for row in history)) if V is not None else None,
                         'final_relative_energy_balance_residual': float(history[-1]['energy_balance_residual_Nmm']/max(abs(work), 1e-30)) if V is not None else None,
                         'work_rule': 'Trapezoidal independently reconstructed moving-grip force times displacement increment; fixed grip performs no work.'},
              'sources': {'frd_sha256': sha(run/'job.frd') if (run/'job.frd').exists() else None,
                          'dat_sha256': sha(run/'job.dat'), 'mesh_sha256': sha(mesh['path']),
                          'state_file_sha256': sha(state_file) if state_file else None,
                          'script_sha256': sha(__file__)},
              'interpretation': 'The same frozen 28-point experimental mask is used. The projected recovery changes field reporting, not the solved dynamics.'}
    save_json(output/'summary.json', report)
    return report


def compare_time_steps(coarse, fine, output):
    coarse, fine = Path(coarse), Path(fine)
    a = np.genfromtxt(coarse/'history.csv', delimiter=',', names=True)
    b = np.genfromtxt(fine/'history.csv', delimiter=',', names=True)
    sa = json.loads((coarse/'summary.json').read_text()); sb = json.loads((fine/'summary.json').read_text())
    key = sa['force_definition']
    if key != sb['force_definition']:
        raise ValueError('Time-step comparison requires the same force definition')
    bf = np.interp(a['time_s'], b['time_s'], b[key])
    delta = bf-a[key]
    scale = np.sqrt(np.mean(bf**2))
    pa = np.genfromtxt(coarse/'path.csv', delimiter=',', names=True)
    pb = np.genfromtxt(fine/'path.csv', delimiter=',', names=True)
    if not np.array_equal(pa['s_mm'], pb['s_mm']):
        raise ValueError('Path coordinates differ')
    mask = np.isfinite(pa['direct_gradient'])&np.isfinite(pb['direct_gradient'])
    pd = pa['direct_gradient'][mask]-pb['direct_gradient'][mask]
    report = {'coarse': coarse.name, 'fine': fine.name, 'force_definition': key,
              'force_curve_normalized_RMS_difference': float(np.sqrt(np.mean(delta**2))/scale),
              'force_curve_max_abs_difference_N': float(abs(delta).max()),
              '20N_path_direct_RMS_difference': float(np.sqrt(np.mean(pd**2))),
              '20N_path_direct_max_abs_difference': float(abs(pd).max()),
              'common_path_samples': int(mask.sum()),
              'predeclared_acceptance': {'force_curve_normalized_RMS_below': .005, '20N_path_direct_RMS_below': .002},
              'passed': bool(np.sqrt(np.mean(delta**2))/scale < .005 and np.sqrt(np.mean(pd**2)) < .002),
              'interpretation': 'Temporal sensitivity is judged by numerical response changes, not experimental RMSE.'}
    save_json(output, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--model', choices=['SR', 'NN8', 'NN4x2'], required=True)
    parser.add_argument('--energy', choices=('laurent', 'pysr'), default='laurent')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--states', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze_run(args.run, args.mesh, args.model, args.output,
                                args.states, energy_case=args.energy), indent=2))
