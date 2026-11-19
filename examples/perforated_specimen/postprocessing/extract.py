from pathlib import Path
import csv
import hashlib
import json
import re
import numpy as np
import geometry as POST
import sampling as h
import select_state as SELECTOR
CASE_ROOT=Path(__file__).resolve().parents[1]
HERE=CASE_ROOT/'results/two_term'
NAME='CASE'
EXPERIMENT=list(csv.DictReader((CASE_ROOT/'inputs/coarse/zhan_fig11_experiment.csv').open()))
POSITIONS=np.array([float(r['path_position_mm']) for r in EXPERIMENT])
TARGET=np.array([float(r['maximum_principal_stretch']) for r in EXPERIMENT])
MESHES={'coarse':'figure10.msh','fine':'figure10_fine.msh'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def save_rows(path, headers, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)

def field(case, mesh, vtk):
    nodes = POST.read_msh2_nodes(case / MESHES[mesh])
    points, cells, node_ids = POST.read_legacy_vtk(vtk)
    reference = np.asarray([nodes.get(int(n), [np.nan] * 3) for n in node_ids])
    faces, owners = POST.front_surface(cells, reference)
    stretches = POST.maximum_stretch_from_geometry(cells, reference, points)
    nodal = POST.nodal_projection(faces, owners, reference, stretches)
    pred, _, mapped = h.sample_positions(POST, faces, reference, points, nodal, POSITIONS)
    s, xy, path, current = POST.sample_reference_path(
        faces, reference, points, nodal, *POST.reference_path_endpoints())
    return {'points': points, 'reference': reference, 'cells': cells, 'node_ids': node_ids,
            'faces': faces, 'owners': owners, 'cell_stretch': stretches, 'nodal': nodal,
            'experiment_prediction': pred, 'experiment_mapped': mapped,
            's': s, 'reference_xy': xy, 'path': path, 'current_xy': current}

def path_metrics(data):
    i = int(np.nanargmax(data['path']))
    return {'minimum': float(np.nanmin(data['path'])), 'maximum': float(data['path'][i]),
            'maximum_position_mm': float(data['s'][i]),
            'sampling_spacing_mm': float(np.diff(data['s'])[0]),
            'material_segments_mm': [[float(data['s'][a]), float(data['s'][b - 1])]
                                     for a, b in POST.contiguous_valid_segments(np.isfinite(data['path']))]}

def segment_metrics(prediction, common, data):
    result = []
    for number, (a, b) in enumerate(POST.contiguous_valid_segments(np.isfinite(data['path'])), 1):
        start, end = data['s'][a], data['s'][b - 1]
        selected = common & (POSITIONS >= start) & (POSITIONS <= end)
        result.append({'segment': number, 'sampled_s_range_mm': [float(start), float(end)],
                       'metrics': h.errors(prediction, TARGET, POSITIONS, selected)})
    return result

def case_results(mesh):
    case = HERE / mesh
    execution = json.loads((case / 'execution.json').read_text())
    log = (case / f'{NAME}_0001.out').read_text()
    assert execution['normal_termination'] and 'NORMAL TERMINATION' in log
    assert not re.search(r'NEGATIVE VOLUME|\bNaN\b', log)
    state = json.loads((case / 'selected_state.json').read_text())
    data = field(case, mesh, case / 'selected_state.vtk')
    POST.write_path_csv(case / 'path_maximum_stretch.csv', data['s'], data['reference_xy'],
                        data['path'], data['current_xy'])
    rows, times, displacement, forces = h.reaction_history(SELECTOR, case / f'{NAME}T01.csv')
    assert times[-1] >= .1799, ('Full run history missing', mesh, times[-1])
    index = int(np.argmin(abs(times - state['selected_animation_time_s'])))
    assert abs(float(forces[index]) - state['moving_grip_reaction_N']) < 1e-10
    frame_map = json.loads((case / 'converted_frames.json').read_text())
    cached = {state['selected_animation_index']: data}
    frame_records = []
    for number, item in sorted(frame_map.items(), key=lambda pair: int(pair[0])):
        frame = int(number)
        if frame not in cached:
            cached[frame] = field(case, mesh, case / item['vtk'])
        i = int(np.argmin(abs(times - item['time_s'])))
        frame_records.append({'animation_index': frame, 'time_s': item['time_s'],
                              'force_N': float(forces[i]), 'vtk': item['vtk'],
                              'vtk_sha256': sha(case / item['vtk'])})
    bracket = [(a, b) for a, b in zip(frame_records, frame_records[1:])
               if a['force_N'] <= 20 <= b['force_N']]
    assert bracket, ('Converted animation fields do not bracket 20 N', frame_records)
    a, b = min(bracket, key=lambda pair: abs(pair[0]['time_s'] - state['selected_animation_time_s']))
    estimated, alpha = h.force_interpolation(cached[a['animation_index']]['experiment_prediction'],
                                             cached[b['animation_index']]['experiment_prediction'],
                                             a['force_N'], b['force_N'])
    path20, _ = h.force_interpolation(cached[a['animation_index']]['path'],
                                     cached[b['animation_index']]['path'], a['force_N'], b['force_N'])
    crossings = np.flatnonzero((forces[:-1] <= 20) & (forces[1:] >= 20)
                              & (times[:-1] > .0018) & (times[1:] < .1782))
    i = min(crossings, key=lambda j: abs(times[j] - state['selected_animation_time_s']))
    beta = (20 - forces[i]) / (forces[i + 1] - forces[i])
    t20 = float(times[i] + beta * (times[i + 1] - times[i]))
    u20 = float(displacement[i] + beta * (displacement[i + 1] - displacement[i]))
    metadata = json.loads((case / 'mesh_metadata.json').read_text())
    top = np.isin(data['node_ids'], metadata['top_node_ids'])
    top_u = data['points'][top, 1] - data['reference'][top, 1]
    cycles = re.findall(r'^\s*(\d+)\s+([.\dEe+\-]+)\s+([.\dEe+\-]+)\s+NODE\s+\d+\s+([.\d+\-]+)%', log, re.M)
    kinetic = np.array([float(row['KINETIC ENERGY']) for row in rows])
    internal = np.array([float(row['INTERNAL ENERGY']) for row in rows])
    ratio = np.divide(100 * kinetic, internal, out=np.full_like(kinetic, np.nan), where=internal > 1e-10)
    report = {'mesh': mesh, 'mesh_nodes': metadata['nodes'], 'mesh_prisms': metadata['prisms'],
              'normal_termination': True, 'history_end_s': float(times[-1]),
              'selected_state': state, 'selected_force_target_error_percent':
              float(100 * (forces[index] - 20) / 20),
              'saved_frames': frame_records,
              'path': path_metrics(data), 'cell_stretch_max': float(np.nanmax(data['cell_stretch'])),
              'top_displacement_min_mm': float(top_u.min()), 'top_displacement_max_mm': float(top_u.max()),
              'top_displacement_spread_mm': float(np.ptp(top_u)),
              'history_interpolated_20N': {'time_s': t20, 'grip_displacement_mm': u20},
              'force_interpolated_20N_estimate': {
                  'method': 'Linear interpolation of stretches in generalized force between two saved fields; this is an estimate, not a saved equilibrium field.',
                  'bracketing_frames': [a, b], 'upper_frame_weight': alpha,
                  'estimated_time_s': float((1 - alpha) * a['time_s'] + alpha * b['time_s'])},
              'last_solver_progress': {'cycle': int(cycles[-1][0]), 'time_s': float(cycles[-1][1]),
                                      'dt_s': float(cycles[-1][2]), 'printed_energy_error_percent': float(cycles[-1][3])},
              'source_hashes': {p.name: sha(p) for p in [case / MESHES[mesh], case / 'selected_state.vtk',
                               case / 'selected_state.json', case / 'material.meta',
                               case / f'{NAME}_0000.rad', case / f'{NAME}_0001.rad']},
              'execution': execution}
    save_rows(case / 'force_displacement.csv',
              ['time_s', 'grip_displacement_mm', 'force_from_work_N', 'kinetic_energy_Nmm',
               'internal_energy_Nmm', 'kinetic_internal_percent'], zip(times, displacement, forces, kinetic, internal, ratio))
    save_rows(case / 'experimental_point_errors.csv',
              ['s_mm', 'experiment_stretch', 'selected_stretch', 'force_20N_stretch_estimate',
               'selected_error', 'force_20N_error', 'covered'],
              zip(POSITIONS, TARGET, data['experiment_prediction'], estimated,
                  data['experiment_prediction'] - TARGET, estimated - TARGET,
                  np.isfinite(data['experiment_prediction']).astype(int)))
    save_rows(case / 'force_interpolated_20N_path.csv', ['s_mm', 'stretch_estimate'], zip(data['s'], path20))
    save_json(case / 'prediction_metrics.json', report)
    return report, data, estimated, path20, (times, displacement, forces, ratio)

def compare_paths(s, coarse, fine):
    valid = np.isfinite(coarse) & np.isfinite(fine)
    delta = fine[valid] - coarse[valid]
    return {'common_uniform_path_samples': int(valid.sum()),
            'rms_fine_minus_coarse': float(np.sqrt(np.mean(delta ** 2))),
            'mae_fine_minus_coarse': float(np.mean(abs(delta))),
            'max_abs_fine_minus_coarse': float(max(abs(delta))),
            'path_peak_change': float(np.nanmax(fine) - np.nanmax(coarse)),
            'max_difference_s_mm': float(s[np.flatnonzero(valid)[np.argmax(abs(delta))]])}
