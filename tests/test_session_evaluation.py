import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch

from gridcorner.session_evaluation import (align_corner_reference, board_points, error_statistics,
                                            evaluate_session, fit_calibration, intrinsic_errors, load_session)


def synthetic_views(count=12):
    matrix = np.array([[820., 0, 320.], [0, 835., 240.], [0, 0, 1.]])
    objects = board_points(5, 7, .04)
    records = []
    for i in range(count):
        rotation = np.array([.1 + .045 * i, -.28 + .04 * i, .03 * i])
        translation = np.array([-.12 + .006 * i, -.09 + .003 * i, .85 + .035 * i])
        points = cv2.projectPoints(objects, rotation, translation, matrix, np.zeros(5))[0].reshape(-1, 2)
        records.append({'file_name': f'{i:02d}.png', 'image_size': [640, 480],
                        'image_points': points.tolist(), 'calibration_eligible': True})
    return matrix, records


class SessionCalibrationTests(unittest.TestCase):
    def test_recovers_intrinsics_and_reports_pointwise_reprojection_rms(self):
        reference, records = synthetic_views()
        result = fit_calibration(records, 5, 7, .04, 'none')
        self.assertEqual(result['status'], 'ok')
        np.testing.assert_allclose(result['camera_matrix'], reference, atol=.1)
        self.assertLess(result['rms_reprojection_error_px'], .001)
        distances = [e for view in result['views'] for e in view['per_point_error_px']]
        self.assertAlmostEqual(result['reprojection_error']['rms_px'], np.sqrt(np.mean(np.square(distances))))
        np.testing.assert_allclose(result['distortion_coefficients'], 0, atol=1e-12)

    def test_ground_truth_is_not_used_and_rejected_views_do_not_enter_fit(self):
        _, records = synthetic_views()
        expected = fit_calibration(records, 5, 7, .04)
        for record in records:
            record['target_points'] = np.full((35, 2), 99999.).tolist()
            record['ground_truth_camera_matrix'] = np.eye(3).tolist()
        records.append({'file_name': 'bad.png', 'image_size': [640, 480],
                        'image_points': [[float('nan'), 0]] * 35, 'calibration_eligible': False})
        actual = fit_calibration(records, 5, 7, .04)
        self.assertEqual(actual['num_views'], 12)
        np.testing.assert_array_equal(actual['camera_matrix'], expected['camera_matrix'])

    def test_insufficient_views_produce_no_invented_intrinsics(self):
        _, records = synthetic_views(2)
        result = fit_calibration(records, 5, 7, .04)
        self.assertEqual(result['status'], 'insufficient_usable_views')
        self.assertIsNone(result['camera_matrix'])
        self.assertIsNone(result['rms_reprojection_error_px'])

    def test_corner_scoring_aligns_flips_and_intrinsic_errors_have_explicit_units(self):
        _, records = synthetic_views(1)
        target = np.array(records[0]['image_points'])
        prediction = target.reshape(5, 7, 2)[::-1, ::-1].reshape(-1, 2).copy()
        aligned, mask, permutation = align_corner_reference(prediction, target, np.ones(35, bool), 5, 7, [640, 480])
        np.testing.assert_array_equal(aligned, prediction)
        self.assertTrue(mask.all())
        self.assertEqual(permutation[0], 34)
        reference = np.array([[100., 0, 50], [0, 200, 40], [0, 0, 1]])
        estimate = reference.copy(); estimate[0, 0] += 1; estimate[0, 2] -= 2
        errors = intrinsic_errors(estimate, reference)
        self.assertEqual(errors['fx']['absolute_relative_error_percent'], 1)
        self.assertEqual(errors['cx']['signed_error_px'], -2)
        self.assertEqual(error_statistics([])['num_points'], 0)

    def test_synthetic_session_uses_only_annotation_list_and_can_be_renamed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'any_name'; (root / 'images').mkdir(parents=True)
            matrix, records = synthetic_views(3)
            labels = []
            for record in records:
                cv2.imwrite(str(root / 'images' / record['file_name']), np.zeros((480, 640), np.uint8))
                labels.append({**record, 'inner_pattern_size': [7, 5], 'session_id': 'one'})
            cv2.imwrite(str(root / 'extra.png'), np.zeros((480, 640), np.uint8))
            (root / 'ground_truth.json').write_text(json.dumps({'info': {'camera_matrix': matrix.tolist(),
                                                                      'square_size_m': .04}, 'records': labels}))
            session = load_session({'name': 'renamed', 'input': str(root), 'ground_truth': 'ground_truth.json'})
            self.assertEqual(len(session['views']), 3)
            self.assertEqual((session['rows'], session['cols']), (5, 7))
            self.assertEqual(session['square_size_unit'], 'meters')

    def test_real_session_exports_every_overlay_even_if_no_fit_is_possible(self):
        class FakeDetector:
            def __call__(self, images, specs, sizes):
                self_input_shape = tuple(images.shape)
                assert self_input_shape[0] == 1
                points = torch.tensor([[[10., 10.], [20., 10.], [30., 10.],
                                        [10., 20.], [20., 20.], [30., 20.]]])
                return {'points': points, 'point_quality': torch.ones(1, 6),
                        'heatmap_grid': {'fit_valid': torch.tensor([True]), 'calibration_valid': torch.tensor([False])}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); inputs = root / 'photos'; inputs.mkdir()
            for name in ['frame.png', 'frame.jpg']:
                cv2.imwrite(str(inputs / name), np.zeros((48, 64), np.uint8))
            session = load_session({'name': 'real', 'input': str(inputs), 'rows': 2, 'cols': 3})
            summary = evaluate_session(FakeDetector(), session, torch.device('cpu'), root / 'output')
            self.assertEqual(summary['num_images'], 2)
            self.assertEqual(summary['num_calibration_views'], 0)
            self.assertNotIn('corner_error_all_views', summary)
            self.assertIsNone(summary['intrinsic_error'])
            self.assertEqual(len(list((root / 'output/overlays').glob('*.png'))), 2)
            self.assertTrue((root / 'output/per_view.csv').is_file())
            records = json.loads((root / 'output/predictions.json').read_text())['records']
            self.assertTrue(all('model_calibration_invalid' in record['rejection_reasons'] for record in records))


if __name__ == '__main__':
    unittest.main()
