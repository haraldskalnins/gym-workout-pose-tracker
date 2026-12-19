import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gym
import portable_pose


class PortablePoseTest(unittest.TestCase):
    def test_landmark_conversion_preserves_image_aspect_ratio(self):
        points = [SimpleNamespace(x=.5, y=.25, z=0, visibility=.9, presence=.8)
                  for _ in range(33)]
        world = [SimpleNamespace(x=.1, y=-.2, z=.3) for _ in points]
        points[15].visibility = .1
        result = SimpleNamespace(pose_landmarks=[points], pose_world_landmarks=[world])
        frame = portable_pose.convert_result(result, 1920, 1080, 1.5)
        self.assertEqual(frame['time'], 1.5)
        self.assertEqual(frame['joints']['leftKnee'], [.5, .421875, .8])
        self.assertEqual(frame['joints3d']['leftKnee'], [.1, .2, -.3])
        self.assertIn('neck', frame['joints'])
        self.assertNotIn('leftWrist', frame['joints'])
        self.assertNotIn('leftWrist', frame['joints3d'])

    def test_no_person_is_empty_frame(self):
        result = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        self.assertEqual(portable_pose.convert_result(result, 640, 480, 1),
                         {'time': 1, 'joints': {}, 'joints3d': {}})

    def test_windows_dispatch_for_video_and_camera(self):
        with patch.object(gym.sys, 'platform', 'win32'), \
                patch('portable_pose.extract_frames', return_value=[]) as video, \
                patch('portable_pose.extract_image', return_value={}) as image:
            path = Path('clip.mp4')
            gym.extract_frames(path, 5)
            gym.extract_image(path)
            video.assert_called_once_with(path, 5)
            image.assert_called_once_with(path)

    def test_windows_2d_mode_uses_only_image_landmarks(self):
        frames = [{'joints': {'leftKnee': [0, 0, 1]}, 'joints3d': {'leftKnee': [0, 0, 0]}}]
        with patch.object(gym.sys, 'platform', 'win32'), \
                patch('portable_pose.extract_frames', return_value=frames):
            result = gym.extract_frames(Path('clip.mp4'), 3, use_3d=False)
        self.assertEqual(result[0]['joints'], {'leftKnee': [0, 0, 1]})
        self.assertEqual(result[0]['joints3d'], {})

    @unittest.skipUnless(os.environ.get('GYM_PORTABLE_SMOKE') == '1',
                         'Requires MediaPipe and downloaded model')
    def test_real_image_and_video_backend(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / 'frame.jpg'
            video = Path(tmp) / 'clip.avi'
            blank = np.zeros((128, 128, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image), blank))
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (128, 128))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(10):
                    writer.write(blank)
            finally:
                writer.release()
            frame = portable_pose.extract_image(image)
            self.assertIn('joints3d', frame)
            frames = portable_pose.extract_frames(video, 5)
            self.assertGreaterEqual(len(frames), 4)
            self.assertTrue(all('joints' in frame for frame in frames))
