"""Recompute the manuscript comparison from the archived solver histories."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from run_quadratic import input_decks


ARCHIVE = Path(__file__).resolve().parent / 'results'

HISTORY_COLUMNS = (
    'time_ms', 'normal_force_N', 'normal_velocity_m_s',
    'strain_energy_J', 'kinetic_energy_J',
)
FIELDS_COLUMNS = ('time_ms', 'normal_diameter_mm')
COMPARISON_METRICS = (
    'peak_force_N', 'contact_duration_ms', 'max_axial_compression_mm',
    'rebound_normal_speed_m_s', 'restitution', 'peak_strain_energy_J',
)


def read_radioss_history(path, expected_sha256):
    contents = path.read_bytes()
    if path.suffix == '.gz':
        contents = gzip.decompress(contents)
    if hashlib.sha256(contents).hexdigest() != expected_sha256:
        raise ValueError(f'{path}: differs from the manuscript history')
    with io.StringIO(contents.decode('utf-8')) as file:
        header = next(csv.reader(file))
        data = np.loadtxt(file, delimiter=',')
    offset = data.shape[1] - len(header)
    contact_start = next(i for i, name in enumerate(header) if 'Ball_plate_contact' in name)
    time_s = data[:, 0]
    normal_impulse = -data[:, contact_start + offset + 2]
    result = np.column_stack((
        1000 * time_s,
        np.gradient(normal_impulse, time_s),
        data[:, 5] / data[0, 6] / 1000,
        data[:, 1] / 1000,
        data[:, 2] / 1000,
    ))
    return validate_series(path, result)


def validate_series(path, data):
    if data.ndim != 2 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError(f'{path}: expected at least two complete finite rows')
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f'{path}: time must increase strictly')
    return data


def read_numeric_csv(path, columns):
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        data = np.array([[float(row[column]) for column in columns] for row in reader])
    return validate_series(path, data)


def calculate_metrics(history, fields):
    time, force, velocity, strain_energy, kinetic_energy = history.T
    peak_force = float(force.max())
    threshold = max(0.01, 0.001 * peak_force)
    active = np.flatnonzero(force > threshold)
    if not len(active) or active[-1] >= len(time) - 1 or velocity[0] >= 0:
        raise ValueError('A complete impact requires approach, contact, and rebound samples')
    first, last = active[[0, -1]]
    start_of_rebound_average = max(last + 1, 4 * len(time) // 5)
    rebound_velocity = float(velocity[start_of_rebound_average:].mean())
    if rebound_velocity <= 0:
        raise ValueError('Ball does not rebound away from the plate')
    normal_compression = None
    if fields is not None:
        diameter = fields[:, 1]
        normal_compression = float(diameter[0] - diameter.min())
    return {
        'initial_kinetic_energy_J': float(kinetic_energy[0]),
        'peak_force_N': peak_force,
        'force_threshold_N': threshold,
        'contact_start_ms': float(time[first]),
        'contact_end_ms': float(time[last]),
        'contact_duration_ms': float(time[last] - time[first]),
        'max_axial_compression_mm': normal_compression,
        'rebound_normal_speed_m_s': rebound_velocity,
        'restitution': rebound_velocity / float(-velocity[0]),
        'peak_strain_energy_J': float(strain_energy.max()),
    }


def response_paths(mesh, volumetric):
    results = ARCHIVE / mesh
    reference = results / 'lsdyna_history.csv', results / 'lsdyna_fields.csv'
    if volumetric == 'quadratic':
        source = ARCHIVE / 'quadratic' / mesh
        symbolic = source / 'history.csv', source / 'fields.csv'
    else:
        symbolic = results / 'radioss_history.csv', results / 'radioss_fields.csv'
    return reference, symbolic


def compare(root, volumetric='miehe'):
    provenance = json.loads((ARCHIVE / 'provenance.json').read_text(encoding='utf-8'))
    rows = []
    for mesh in ('coarse', 'fine'):
        records = provenance[mesh]
        deck = ARCHIVE.parent / 'inputs' / mesh / 'main.k'
        if hashlib.sha256(deck.read_bytes()).hexdigest() != records['LS-DYNA']['deck_sha256']:
            raise ValueError(f'{deck}: unexpected deck hash')

        reference, symbolic = response_paths(mesh, volumetric)
        if volumetric == 'quadratic':
            name, _ = input_decks(mesh)
            source = symbolic[0].parent
            run = json.loads((source / 'run.json').read_text())
            rebuilt = read_radioss_history(source / f'{name}T01.csv.gz', run['raw_history_sha256'])
        else:
            ref = records['OpenRadioss']
            rebuilt = read_radioss_history(root / ref['source_archive'], ref['history_sha256'])
        saved = read_numeric_csv(symbolic[0], HISTORY_COLUMNS)
        np.testing.assert_allclose(rebuilt, saved, rtol=1e-12, atol=1e-12)
        ab_metrics = calculate_metrics(read_numeric_csv(reference[0], HISTORY_COLUMNS),
                                       read_numeric_csv(reference[1], FIELDS_COLUMNS))
        sr_fields = read_numeric_csv(symbolic[1], FIELDS_COLUMNS)
        sr_metrics = calculate_metrics(saved, sr_fields)
        mesh_rows = []
        for key in COMPARISON_METRICS:
            ab = ab_metrics[key]
            sr = sr_metrics[key]
            mesh_rows.append((key, ab, sr, 100 * (sr / ab - 1)))
        if volumetric == 'quadratic':
            if len(saved) != run['history_samples'] or len(sr_fields) != run['saved_frames']:
                raise ValueError(f'{mesh}: incomplete quadratic archive')
            with (source / 'comparison.csv').open(newline='') as file:
                expected = list(csv.reader(file))[1:]
            if tuple(row[0] for row in expected) != COMPARISON_METRICS:
                raise ValueError(f'{mesh}: unexpected metrics in the archived table')
            np.testing.assert_allclose([row[1:] for row in mesh_rows],
                                       np.array([row[1:] for row in expected], dtype=float),
                                       rtol=1e-12, atol=1e-12)
        rows.extend((mesh, *row) for row in mesh_rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write the recomputed table as CSV')
    parser.add_argument('--volumetric', choices=('quadratic', 'miehe'), default='quadratic')
    args = parser.parse_args()
    rows = compare(Path(__file__).resolve().parents[2], args.volumetric)
    header = ('mesh', 'quantity', 'lsdyna_ab', 'openradioss_sr', 'sr_vs_ab_percent')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='', encoding='utf-8') as output:
            writer = csv.writer(output, lineterminator='\n')
            writer.writerow(header)
            writer.writerows(rows)
    else:
        print(','.join(header))
        for row in rows:
            print(','.join(map(str, row)))


if __name__ == '__main__':
    main()
