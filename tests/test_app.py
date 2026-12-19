import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import app


class ReportTest(unittest.TestCase):
    def test_photo_upload_returns_still_pose_without_repetitions(self):
        handler = object.__new__(app.Handler)
        handler.path = '/api/analyze?suffix=.heic&exercise=squat'
        handler.headers = {'X-Gym-Local': '1', 'Content-Length': '4'}
        handler.rfile = io.BytesIO(b'heic')
        handler.json = Mock()
        frame = {'joints': {'leftHip': [0, 2], 'leftKnee': [0, 1], 'leftAnkle': [0, 0]}}

        def convert(command, **kwargs):
            Path(command[-1]).write_bytes(b'jpeg')

        with patch.object(app.sys, 'platform', 'darwin'), \
                patch('app.subprocess.run', side_effect=convert), \
                patch('gym.extract_image', return_value=frame):
            handler.do_POST()
        result = handler.json.call_args.args[0]
        self.assertTrue(result['still_image'])
        self.assertEqual(result['photo'], 'anBlZw==')
        self.assertEqual(result['mode'], 'pose')
        self.assertIsNone(result['reps'])
        self.assertIsNone(result['hold'])
        self.assertIsNone(result['score'])

    def test_pushup_report_has_scores_and_corrective_feedback(self):
        straight = {'leftShoulder': [0, 0], 'leftHip': [1, 0],
                    'leftAnkle': [2, 0], 'leftKnee': [1.5, 0],
                    'leftElbow': [0, -0.5], 'leftWrist': [0, -1]}
        bent = dict(straight, leftWrist=[0.5, -0.5])
        frames = [{'joints': straight}] + [{'joints': bent}] * 3 + [{'joints': straight}]
        report = app.report(frames, 'pushup', 5)
        self.assertEqual(report['reps'], 1)
        self.assertEqual(report['score'], 100)
        self.assertEqual(len(report['timeline']), 5)
        for frame in frames:
            frame['joints'] = dict(frame['joints'], leftHip=[1, 1])
        report = app.report(frames, 'pushup', 5)
        self.assertLess(report['score'], 100)
        self.assertTrue(any('Needs attention' in cue for cue in report['feedback']))

    def test_closest_match_for_partial_squat(self):
        standing = {'leftHip': [0, 2], 'leftKnee': [0, 1], 'leftAnkle': [0, 0]}
        partial = dict(standing, leftHip=[-1, 1.8])
        frames = [{'joints': standing}] * 3 + [{'joints': partial}] * 3
        result = app.report(frames, 'auto', 5)
        self.assertEqual(result['exercise'], 'squat')
        self.assertTrue(result['uncertain'])
        self.assertIn('lunge', result['alternatives'])

    def test_cached_pose_can_be_reclassified(self):
        from unittest.mock import Mock
        handler = object.__new__(app.Handler)
        handler.path = '/api/report?exercise=squat&token=test-token'
        handler.headers = {'X-Gym-Local': '1'}
        handler.json = Mock()
        joints = {'leftHip': [0, 2], 'leftKnee': [0, 1], 'leftAnkle': [0, 0]}
        app.Handler.cached_pose = ('test-token', [{'joints': joints}] * 3, 5)
        try:
            handler.do_POST()
            result = handler.json.call_args.args[0]
            self.assertEqual(result['exercise'], 'squat')
            self.assertEqual(result['token'], 'test-token')
        finally:
            app.Handler.cached_pose = None

    def test_unknown_and_missing_poses(self):
        self.assertIn('error', app.report([], 'auto', 5))
        self.assertIn('error', app.report([{'joints': {}}], 'squat', 5))

    def test_frontal_squat_report_does_not_grade_distorted_angles(self):
        def pose(height):
            joints = {}
            for side, x in [('left', 0), ('right', 0.3)]:
                joints.update({side + 'Shoulder': [x, height + 1],
                               side + 'Hip': [x, height],
                               side + 'Knee': [x, height / 2],
                               side + 'Ankle': [x, 0]})
            return {'joints': joints}
        frames = [pose(2)] * 3 + [pose(1.2)] * 3 + [pose(2)] * 3
        result = app.report(frames, 'auto', 5)
        self.assertEqual(result['exercise'], 'squat')
        self.assertEqual(result['rep_method'], 'hip-height')
        self.assertEqual(result['reps'], 1)
        self.assertIsNone(result['score'])

    def test_static_squat_is_assessed_as_hold(self):
        joints = {'leftShoulder': [-1, 2], 'leftHip': [-1, 1],
                  'leftKnee': [0, 1], 'leftAnkle': [0, 0],
                  'rightShoulder': [-0.8, 2], 'rightHip': [-0.8, 1],
                  'rightKnee': [0.2, 1], 'rightAnkle': [0.2, 0]}
        frames = [{'joints': joints}] * 10
        for selection in ('auto', 'squat'):
            with self.subTest(selection=selection):
                result = app.report(frames, selection, 5)
                self.assertEqual(result['exercise'], 'squat-hold')
                self.assertEqual(result['mode'], 'hold')
                self.assertEqual(result['hold'], 2)
                self.assertEqual(result['score'], 100)

    def test_auto_static_plank(self):
        joints = {'leftShoulder': [0, 1], 'leftHip': [1, 1],
                  'leftKnee': [1.5, 1], 'leftAnkle': [2, 1],
                  'leftElbow': [0, 0.5], 'leftWrist': [0, 0]}
        result = app.report([{'joints': joints}] * 10, 'auto', 5)
        self.assertEqual(result['exercise'], 'plank')
        self.assertEqual(result['hold'], 2)

    def test_unknown_exercise_returns_joint_review(self):
        joints = {'leftHip': [0, 2], 'leftKnee': [0, 1], 'leftAnkle': [0, 0]}
        result = app.report([{'joints': joints}] * 5, 'auto', 5)
        self.assertEqual(result['mode'], 'pose')
        self.assertEqual(result['measurements'][0]['joint'], 'knee')
        self.assertIsNone(result['score'])

    def test_hold_report(self):
        joints = {'leftShoulder': [0, 0], 'leftHip': [1, 0],
                  'leftKnee': [1.5, 0], 'leftAnkle': [2, 0]}
        result = app.report([{'joints': joints}] * 5, 'plank', 5)
        self.assertIsNone(result['reps'])
        self.assertEqual(result['hold'], 1)
        self.assertEqual(result['score'], 100)
