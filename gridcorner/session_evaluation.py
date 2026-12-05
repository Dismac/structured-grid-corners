"""Image-only detection followed by independent OpenCV calibration for each session."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import resolve_image
from .geometry import align_targets, pad_image_list
from .image_io import read_image
from .runtime import save_json

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def error_statistics(errors):
    values = np.asarray(errors, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {'num_points': 0, 'mean_px': None, 'rms_px': None, 'median_px': None,
                'p95_px': None, 'max_px': None}
    return {'num_points': int(values.size), 'mean_px': float(values.mean()),
            'rms_px': float(np.sqrt(np.mean(values ** 2))), 'median_px': float(np.median(values)),
            'p95_px': float(np.quantile(values, .95)), 'max_px': float(values.max())}


def board_points(rows, cols, square_size):
    points = np.zeros((rows * cols, 3), np.float32)
    points[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * square_size
    return points


def load_session(spec):
    root = Path(spec['input']).expanduser().resolve()
    ground_truth = spec.get('ground_truth')
    if ground_truth:
        annotation = Path(ground_truth)
        if not annotation.is_absolute():
            annotation = root / annotation
        data = json.loads(annotation.read_text())
        info = data.get('info', {})
        sources = data.get('records', [])
        if not sources:
            raise ValueError(f"No annotated views in session {spec['name']}")
        sizes = {tuple(record['inner_pattern_size']) for record in sources}
        sessions = {record.get('session_id', 'default') for record in sources}
        if len(sizes) != 1 or len(sessions) != 1:
            raise ValueError('Each evaluation input must contain one session and one board specification')
        cols, rows = next(iter(sizes))
        square_size = float(info.get('square_size_m', spec.get('square_size', 1.0)))
        profiles = [record.get('camera_profile') or info.get('camera_profile', {}) for record in sources]
        if any(profile != profiles[0] for profile in profiles[1:]):
            raise ValueError('Synthetic camera ground truth differs across session views')
        profile = profiles[0]
        if all(key in profile for key in ('fx', 'fy', 'cx', 'cy')):
            reference = np.array([[profile['fx'], 0, profile['cx']],
                                  [0, profile['fy'], profile['cy']], [0, 0, 1]], np.float64)
        elif info.get('camera_matrix') is not None:
            reference = np.asarray(info['camera_matrix'], np.float64)
        else:
            raise ValueError('Synthetic evaluation requires ground-truth camera intrinsics')
        if reference.shape != (3, 3) or not np.isfinite(reference).all() or min(reference[0, 0], reference[1, 1]) <= 0:
            raise ValueError('Invalid synthetic ground-truth camera matrix')
        views = []
        for record in sorted(sources, key=lambda record: record['file_name']):
            points = np.asarray(record['image_points'], np.float64)
            if points.shape != (rows * cols, 2) or not np.isfinite(points).all():
                raise ValueError(f"Invalid ground-truth corners for {record['file_name']}")
            visibility = np.asarray(record.get('visibility', [True] * len(points)), bool)
            if visibility.shape != (len(points),):
                raise ValueError('Visibility shape does not match the corner count')
            views.append({'path': resolve_image(root, annotation, record), 'file_name': record['file_name'],
                          'ground_truth_points': points, 'visibility': visibility})
    else:
        rows, cols = int(spec['rows']), int(spec['cols'])
        square_size = float(spec.get('square_size', 1.0))
        reference = None
        folder = root / spec.get('images', '')
        views = [{'path': path, 'file_name': path.name} for path in sorted(folder.iterdir())
                 if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    if min(rows, cols) < 2 or not np.isfinite(square_size) or square_size <= 0:
        raise ValueError('Board requires at least 2x2 inner corners and a positive square size')
    if not views or len({view['file_name'] for view in views}) != len(views):
        raise ValueError('Session must contain images with distinct file names')
    return {'name': spec['name'], 'root': root, 'views': views, 'rows': int(rows), 'cols': int(cols),
            'square_size': square_size, 'ground_truth_camera_matrix': reference,
            'square_size_unit': 'meters' if ground_truth and 'square_size_m' in info else spec.get('square_size_unit', 'board_square')}


def intrinsic_errors(estimate, reference):
    result = {}
    for name, row, col in [('fx', 0, 0), ('fy', 1, 1), ('cx', 0, 2), ('cy', 1, 2)]:
        difference = float(estimate[row, col] - reference[row, col])
        result[name] = {'estimated_px': float(estimate[row, col]), 'ground_truth_px': float(reference[row, col]),
                        'signed_error_px': difference, 'absolute_error_px': abs(difference)}
        if name in ('fx', 'fy'):
            result[name]['absolute_relative_error'] = abs(difference) / float(reference[row, col])
            result[name]['absolute_relative_error_percent'] = 100 * result[name]['absolute_relative_error']
    return result


def align_corner_reference(predicted, target, visibility, rows, cols, image_size):
    width, height = image_size
    visible = visibility & (target[:, 0] >= 0) & (target[:, 0] < width)
    visible &= (target[:, 1] >= 0) & (target[:, 1] < height)
    aligned, mask, permutations = align_targets(
        torch.tensor(predicted, dtype=torch.float64)[None],
        torch.tensor(target, dtype=torch.float64)[None], torch.tensor(visible)[None],
        torch.tensor([[rows, cols]]))
    return aligned[0].numpy(), mask[0].numpy(), permutations[0].tolist()


def fit_calibration(records, rows, cols, square_size, distortion='brown5', min_views=3):
    if distortion not in {'brown5', 'none'}:
        raise ValueError('distortion must be brown5 or none')
    accepted = [record for record in records if record['calibration_eligible']]
    result = {'status': 'insufficient_usable_views', 'num_views': len(accepted),
              'distortion_model': distortion, 'minimum_views': min_views,
              'camera_matrix': None, 'distortion_coefficients': None,
              'rms_reprojection_error_px': None, 'reprojection_error': None, 'views': []}
    if len(accepted) < min_views:
        return result
    sizes = {tuple(record['image_size']) for record in records}
    if len(sizes) != 1:
        raise ValueError('A calibration session must use one image resolution')
    objects = board_points(rows, cols, square_size)
    flags = 0
    if distortion == 'none':
        flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    try:
        rms, matrix, coefficients, rotations, translations = cv2.calibrateCamera(
            [objects.copy() for _ in accepted],
            [np.asarray(record['image_points'], np.float32) for record in accepted],
            next(iter(sizes)), None, None, flags=flags)
        if (not np.isfinite(rms) or not np.isfinite(matrix).all() or not np.isfinite(coefficients).all()
                or min(matrix[0, 0], matrix[1, 1]) <= 0):
            raise ValueError('Non-finite or non-positive calibration solution')
        errors, fitted = [], []
        for record, rotation, translation in zip(accepted, rotations, translations):
            projected = cv2.projectPoints(objects, rotation, translation, matrix, coefficients)[0].reshape(-1, 2)
            distances = np.linalg.norm(projected - np.asarray(record['image_points']), axis=1)
            if not np.isfinite(distances).all():
                raise ValueError('Non-finite reprojection errors')
            errors.extend(distances.tolist())
            fitted.append({'file_name': record['file_name'], 'rotation_vector': rotation.ravel().tolist(),
                           'translation_vector': translation.ravel().tolist(),
                           'reprojected_points': projected.tolist(), 'error': error_statistics(distances),
                           'per_point_error_px': distances.tolist()})
        result.update(status='ok', camera_matrix=matrix.tolist(), distortion_coefficients=coefficients.ravel().tolist(),
                      rms_reprojection_error_px=float(rms), reprojection_error=error_statistics(errors),
                      views=fitted, image_size=list(next(iter(sizes))), opencv_flags=int(flags))
    except (cv2.error, ValueError) as error:
        result.update(status='failed', reason=str(error))
    return result


def draw_overlay(image, record, rows, cols):
    canvas = image.copy()
    for field, color in [('target_points', (255, 160, 0)), ('image_points', (0, 220, 0)),
                         ('reprojected_points', (255, 0, 255))]:
        if field not in record:
            continue
        points = np.asarray(record[field], np.float64)
        finite = np.isfinite(points).all(1)
        if field == 'image_points' and finite.all():
            grid = np.clip(np.rint(points), -100000, 100000).astype(np.int32).reshape(rows, cols, 2)
            for line in [*grid, *grid.transpose(1, 0, 2)]:
                cv2.polylines(canvas, [line.copy()], False, color, 1, cv2.LINE_AA)
        for point in points[finite]:
            x, y = np.clip(np.rint(point), -100000, 100000).astype(int)
            if field == 'reprojected_points':
                cv2.drawMarker(canvas, (x, y), color, cv2.MARKER_CROSS, 6, 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (x, y), 2, color, 1, cv2.LINE_AA)
    state = 'USED' if record['used_for_calibration'] else 'REJECTED'
    legend = 'Green: prediction'
    if 'target_points' in record:
        legend += ' | blue: GT'
    if 'reprojected_points' in record:
        legend += ' | magenta: reprojection'
    lines = [f"{state}: {record['file_name']}", legend]
    if record.get('corner_error'):
        mean = record['corner_error']['mean_px']
        lines.append(f'Corner mean: {mean:.4f} px' if mean is not None else 'No visible GT corners')
    if record.get('reprojection_error'):
        lines.append(f"Reprojection RMS: {record['reprojection_error']['rms_px']:.4f} px")
    if record['rejection_reasons']:
        lines.append(' / '.join(record['rejection_reasons']))
    for index, line in enumerate(lines):
        cv2.putText(canvas, line, (10, 22 + index * 22), cv2.FONT_HERSHEY_SIMPLEX, .45,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (10, 22 + index * 22), cv2.FONT_HERSHEY_SIMPLEX, .45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


@torch.inference_mode()
def evaluate_session(model, session, device, out_dir, distortion='brown5', min_views=3):
    out_dir = Path(out_dir)
    (out_dir / 'overlays').mkdir(parents=True, exist_ok=True)
    rows, cols = session['rows'], session['cols']
    records = []
    image_size = None
    for index, view in enumerate(session['views']):
        gray, _ = read_image(view['path'])
        height, width = gray.shape
        if image_size is not None and image_size != [width, height]:
            raise ValueError('A calibration session must use one image resolution')
        image_size = [width, height]
        # No corner labels, camera intrinsics or poses enter the detector.
        output = model(pad_image_list([torch.from_numpy(gray)[None]]).to(device),
                       torch.tensor([[rows, cols]], device=device),
                       torch.tensor([[height, width]], device=device))
        points = output['points'][0, :rows * cols].float().cpu().numpy()
        quality = output['point_quality'][0, :rows * cols].float().cpu().numpy()
        fit = output.get('heatmap_grid') or {}
        grid_valid = bool(fit['fit_valid'][0]) if 'fit_valid' in fit else True
        model_valid = bool(fit['calibration_valid'][0]) if 'calibration_valid' in fit else grid_valid
        finite = np.isfinite(points).all()
        inside = finite and bool(((points >= 0) & (points < [width, height])).all())
        reasons = []
        if not grid_valid:
            reasons.append('grid_fit_invalid')
        if not model_valid:
            reasons.append('model_calibration_invalid')
        if not finite:
            reasons.append('non_finite_points')
        elif not inside:
            reasons.append('points_outside_image')
        record = {'file_name': view['file_name'], 'image_size': image_size,
                  'inner_pattern_size': [cols, rows], 'image_points': points.tolist(),
                  'point_quality': quality.tolist(), 'grid_fit_valid': grid_valid,
                  'model_calibration_valid': model_valid, 'calibration_eligible': not reasons,
                  'used_for_calibration': False, 'rejection_reasons': reasons}
        if session['ground_truth_camera_matrix'] is not None and finite:
            target, mask, permutation = align_corner_reference(
                points, view['ground_truth_points'], view['visibility'], rows, cols, image_size)
            distances = np.linalg.norm(points - target, axis=1)
            record.update(target_points=target.tolist(), target_permutation=permutation,
                          corner_evaluation_mask=mask.tolist(), corner_error=error_statistics(distances[mask]),
                          per_point_corner_error_px=[float(value) if visible else None for value, visible in zip(distances, mask)])
        records.append(record)
        print(f"[{session['name']}] {index + 1}/{len(session['views'])} {view['file_name']}: {'eligible' if not reasons else ', '.join(reasons)}", flush=True)
    calibration = fit_calibration(records, rows, cols, session['square_size'], distortion, min_views)
    calibration['square_size'] = session['square_size']
    calibration['square_size_unit'] = session['square_size_unit']
    calibration['intrinsic_error'] = None
    if calibration['status'] == 'ok' and session['ground_truth_camera_matrix'] is not None:
        calibration['ground_truth_camera_matrix'] = session['ground_truth_camera_matrix'].tolist()
        calibration['intrinsic_error'] = intrinsic_errors(np.asarray(calibration['camera_matrix']), session['ground_truth_camera_matrix'])
    by_name = {item['file_name']: item for item in calibration['views']}
    for view, record in zip(session['views'], records):
        fitted = by_name.get(record['file_name'])
        if fitted is not None:
            record.update(used_for_calibration=True, reprojected_points=fitted['reprojected_points'],
                          reprojection_error=fitted['error'])
        elif record['calibration_eligible']:
            record['rejection_reasons'].append('session_calibration_' + calibration['status'])
        _, image = read_image(view['path'])
        overlay_path = out_dir / 'overlays' / (Path(record['file_name']).name + '.overlay.png')
        if not cv2.imwrite(str(overlay_path), draw_overlay(image, record, rows, cols)):
            raise OSError(f'Could not write overlay: {overlay_path}')
    summary = {'name': session['name'], 'status': calibration['status'], 'num_images': len(records),
               'num_eligible_views': sum(record['calibration_eligible'] for record in records),
               'num_calibration_views': len(by_name), 'image_size': image_size,
               'inner_pattern_size': [cols, rows], 'distortion_model': distortion,
               'camera_matrix': calibration['camera_matrix'], 'distortion_coefficients': calibration['distortion_coefficients'],
               'rms_reprojection_error_px': calibration['rms_reprojection_error_px'],
               'reprojection_error': calibration['reprojection_error'], 'intrinsic_error': calibration['intrinsic_error']}
    if session['ground_truth_camera_matrix'] is not None:
        def corner_values(used_only=False):
            return [value for record in records if not used_only or record['used_for_calibration']
                    for value in record.get('per_point_corner_error_px', []) if value is not None]
        summary['corner_error_all_views'] = error_statistics(corner_values())
        summary['corner_error_calibration_views'] = error_statistics(corner_values(True))
        summary['corner_error_policy'] = 'Visible, in-image ground-truth corners; minimum of four row/column flips for scoring only'
    save_json(out_dir / 'summary.json', summary)
    save_json(out_dir / 'calibration.json', calibration)
    # Invalid predictions remain visible as null coordinates in machine-readable output.
    def json_finite(value):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: json_finite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [json_finite(item) for item in value]
        return value
    save_json(out_dir / 'predictions.json', {'records': json_finite(records)})
    with (out_dir / 'per_view.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['file_name', 'calibration_eligible', 'used_for_calibration',
                                                    'corner_mean_error_px', 'reprojection_rms_px', 'rejection_reasons'])
        writer.writeheader()
        for record in records:
            writer.writerow({'file_name': record['file_name'], 'calibration_eligible': record['calibration_eligible'],
                             'used_for_calibration': record['used_for_calibration'],
                             'corner_mean_error_px': record.get('corner_error', {}).get('mean_px'),
                             'reprojection_rms_px': record.get('reprojection_error', {}).get('rms_px'),
                             'rejection_reasons': ';'.join(record['rejection_reasons'])})
    return summary
