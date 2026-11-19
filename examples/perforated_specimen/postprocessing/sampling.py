import numpy as np
import csv

def sample_positions(post, faces, reference, deformed, values, positions):
    """Direct barycentric interpolation at arbitrary reference arc lengths."""
    start, end = post.reference_path_endpoints()
    direction = (end-start) / np.linalg.norm(end-start)
    coordinates = start[None, :] + positions[:, None]*direction[None, :]
    triangles = np.asarray([reference[list(face), :2] for face in faces])
    triangle_values = np.asarray([values[list(face)] for face in faces])
    triangle_deformed = np.asarray([deformed[list(face), :2] for face in faces])
    minimum, maximum = triangles.min(axis=1), triangles.max(axis=1)
    prediction = np.full(len(positions), np.nan)
    mapped = np.full((len(positions), 2), np.nan)
    for index, point in enumerate(coordinates):
        candidate = np.flatnonzero(np.all((minimum-1e-9 <= point) & (point <= maximum+1e-9), axis=1))
        for triangle in candidate:
            a,b,c = triangles[triangle]
            matrix = np.column_stack((b-a,c-a))
            if abs(np.linalg.det(matrix)) < 1e-9:
                continue
            bc = np.linalg.solve(matrix, point-a)
            weights = np.array([1-bc.sum(), *bc])
            if weights.min() >= -1e-9 and weights.max() <= 1+1e-9:
                prediction[index] = weights@triangle_values[triangle]
                mapped[index] = weights@triangle_deformed[triangle]
                break
    return prediction, coordinates, mapped

def errors(prediction, target, positions, common=None):
    valid = np.isfinite(prediction)
    if common is not None:
        valid &= common
    error = prediction[valid]-target[valid]
    maximum_index = np.where(valid)[0][np.argmax(abs(error))]
    return {'valid_points': int(valid.sum()), 'rmse_stretch': float(np.sqrt(np.mean(error**2))),
            'mae_stretch': float(np.mean(abs(error))), 'max_abs_error_stretch': float(max(abs(error))),
            'signed_bias_stretch': float(np.mean(error)),
            'max_error_position_mm': float(positions[maximum_index]),
            'excluded_experiment_positions_mm': positions[~valid].tolist()}

def reaction_history(selector, path):
    rows = list(csv.DictReader(path.open(encoding='utf-8-sig')))
    times = np.array([float(r['time']) for r in rows])
    displacements = np.array([selector.displacement(t) for t in times])
    work = np.array([float(r['EXTERNAL WORK']) for r in rows])
    forces = abs(np.array(selector.local_slopes(displacements.tolist(),work.tolist())))
    return rows,times,displacements,forces

def force_interpolation(lower,upper,lower_force,upper_force,target_force=20.):
    """Estimate a path at target force, using only two bracketing saved fields."""
    assert lower_force<=target_force<=upper_force,(lower_force,target_force,upper_force)
    alpha=(target_force-lower_force)/(upper_force-lower_force)
    valid=np.isfinite(lower)&np.isfinite(upper)
    prediction=np.full_like(lower,np.nan)
    prediction[valid]=(1-alpha)*lower[valid]+alpha*upper[valid]
    return prediction,float(alpha)
