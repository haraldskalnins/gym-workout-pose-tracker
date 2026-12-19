import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import app
import classifier
import gym


def squat_frames(low=1):
    def pose(height):
        return {'joints': {'leftShoulder': [-1, height + 1], 'leftHip': [-1, height],
                           'leftKnee': [0, 1], 'leftAnkle': [0, 0],
                           'leftElbow': [-1, height + .5], 'leftWrist': [-1, height]}}
    standing = {'joints': {'leftShoulder': [0, 3], 'leftHip': [0, 2],
                           'leftKnee': [0, 1], 'leftAnkle': [0, 0],
                           'leftElbow': [0, 2.5], 'leftWrist': [0, 2]}}
    return [dict(standing, time=0)] + [dict(pose(low), time=i / 5) for i in range(1, 4)] + [dict(standing, time=.8)]


class AdvancedTest(unittest.TestCase):
    def test_3d_angle_overrides_flat_projection(self):
        frame = {'joints': {'leftHip': [0, 1], 'leftKnee': [0, 0], 'leftAnkle': [0, -1]},
                 'joints3d': {'leftHip': [0, 1, 1], 'leftKnee': [0, 0, 0], 'leftAnkle': [0, -1, 1]}}
        self.assertAlmostEqual(gym.frame_angles(frame, ('Hip', 'Knee', 'Ankle'))[0], 90)
        del frame['joints3d']
        self.assertAlmostEqual(gym.frame_angles(frame, ('Hip', 'Knee', 'Ankle'))[0], 180)

    def test_measurement_space_does_not_switch_within_clip(self):
        frame = {'joints': {'leftHip': [0, 1], 'leftKnee': [0, 0], 'leftAnkle': [0, -1]},
                 'joints3d': {'leftHip': [0, 1, 1], 'leftKnee': [0, 0, 0], 'leftAnkle': [0, -1, 1]}}
        missing = {'joints': frame['joints']}
        selected = gym.measurement_frames([frame, frame, missing])
        self.assertEqual(selected[0]['angle_space'], '3D')
        self.assertEqual(gym.frame_angles(selected[2], ('Hip', 'Knee', 'Ankle')), [])
        selected = gym.measurement_frames([frame, missing, missing])
        self.assertEqual(selected[0]['angle_space'], '2D')
        self.assertAlmostEqual(gym.frame_angles(selected[0], ('Hip', 'Knee', 'Ankle'))[0], 180)

    def test_repetition_details_are_timestamped(self):
        result = app.report(squat_frames(), 'squat', 5)
        self.assertEqual(result['reps'], 1)
        self.assertEqual(len(result['rep_details']), 1)
        rep = result['rep_details'][0]
        self.assertEqual((rep['start'], rep['end']), (0, .8))
        self.assertAlmostEqual(rep['min'], 90)

    def test_training_persists_distinct_confirmed_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'training.json'
            first, second = squat_frames(), squat_frames(1.05)
            self.assertEqual(classifier.add_example(first, 'squat', path), 1)
            self.assertEqual(classifier.add_example(first, 'squat', path), 1)
            self.assertIsNone(classifier.predict(first, classifier.load_examples(path)))
            self.assertEqual(classifier.add_example(second, 'squat', path), 2)
            result = app.report(first, 'auto', 5, classifier.load_examples(path))
            self.assertEqual(result['exercise'], 'squat')
            self.assertTrue(result['learned'])
            self.assertTrue(result['uncertain'])

    def test_live_snapshot_accumulates_pose_samples(self):
        handler = object.__new__(app.Handler)
        handler.headers = {'X-Gym-Local': '1', 'Content-Length': '4'}
        handler.rfile = io.BytesIO(b'jpeg')
        handler.path = '/api/live?exercise=squat&fps=1'
        handler.json = Mock()
        frame = squat_frames()[0]
        try:
            with patch('gym.extract_image', return_value=frame.copy()):
                handler.do_POST()
                first = handler.json.call_args.args[0]
                self.assertEqual(first['frames'], 1)
                handler.path += '&token=' + first['token']
                handler.rfile = io.BytesIO(b'jpeg')
                handler.do_POST()
                second = handler.json.call_args.args[0]
                self.assertEqual(second['frames'], 2)
                self.assertEqual(first['token'], second['token'])
        finally:
            app.Handler.cached_pose = None
