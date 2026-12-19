import unittest
import gym


def frame(knee):
    import math
    radians = math.radians(knee)
    return {'joints': {'leftKnee': [0, 0], 'leftHip': [0, 1],
                       'leftAnkle': [math.sin(radians), math.cos(radians)]}}


class SquatTest(unittest.TestCase):
    def test_complete_repetition(self):
        total, valid, reps, lowest, _ = gym.analyze(map(frame, [170, 140, 90, 140, 170]))
        self.assertEqual((total, valid, reps), (5, 5, 1))
        self.assertAlmostEqual(lowest, 90)

    def test_arm_exercises_count_complete_cycle(self):
        def arm_frame(degrees):
            joints = frame(degrees)['joints']
            return {'joints': {name.replace('Hip', 'Shoulder').replace('Knee', 'Elbow').replace('Ankle', 'Wrist'): point
                               for name, point in joints.items()}}
        for exercise in ('pushup', 'curl', 'shoulder-press'):
            with self.subTest(exercise=exercise):
                self.assertEqual(gym.analyze(map(arm_frame, [170, 45, 170]), exercise)[2], 1)

    def test_auto_rejects_missing_pose_and_recognizes_static_curl(self):
        self.assertIsNone(gym.detect_exercise([{'joints': {}}] * 10))
        joints = {'leftShoulder': [0, 0.8], 'leftElbow': [0, 0.5],
                  'leftWrist': [0.2, 0.5], 'leftHip': [0, 0.2]}
        self.assertEqual(gym.detect_exercise([{'joints': joints}] * 10), 'curl-hold')

    def test_auto_detects_possible_curl(self):
        straight = {'leftShoulder': [0, 0.8], 'leftElbow': [0, 0.5],
                    'leftWrist': [0, 0.2], 'leftHip': [0, 0.2]}
        bent = dict(straight, leftWrist=[0.1, 0.7])
        frames = [{'joints': straight}] + [{'joints': bent}] * 3 + [{'joints': straight}]
        self.assertEqual(gym.detect_exercise(frames), 'curl')

    def test_squat_cycles_outweigh_lingering_bent_arm_pose(self):
        standing = {'leftHip': [0, 2], 'leftKnee': [0, 1], 'leftAnkle': [0, 0],
                    'leftShoulder': [0, 3], 'leftElbow': [0, 2.6], 'leftWrist': [0, 2.2]}
        arms_bent = dict(standing, leftWrist=[0.1, 2.9])
        squat = {'leftHip': [-1, 1], 'leftKnee': [0, 1], 'leftAnkle': [0, 0],
                 'leftShoulder': [-1, 2], 'leftElbow': [-1, 1.6], 'leftWrist': [-0.9, 1.9]}
        frames = ([{'joints': standing}] + [{'joints': arms_bent}] * 30 +
                  [{'joints': squat}] * 3 + [{'joints': arms_bent}] * 20 +
                  [{'joints': squat}] * 3 + [{'joints': arms_bent}] * 20)
        self.assertEqual(gym.analyze(frames, 'curl')[2], 0)
        self.assertEqual(gym.analyze(frames, 'squat')[2], 2)
        self.assertEqual(gym.detect_exercise(frames), 'squat')

    def test_auto_detects_squat_and_lunge(self):
        standing = {'leftHip': [0, 2], 'leftKnee': [0, 1], 'leftAnkle': [0, 0],
                    'rightHip': [0.2, 2], 'rightKnee': [0.2, 1], 'rightAnkle': [0.2, 0]}
        squat = {'leftHip': [-1, 1], 'leftKnee': [0, 1], 'leftAnkle': [0, 0],
                 'rightHip': [-0.8, 1], 'rightKnee': [0.2, 1], 'rightAnkle': [0.2, 0]}
        lunge = dict(squat, rightHip=[-1, 1], rightKnee=[-2, 1], rightAnkle=[-2, 0])
        for exercise, bent in [('squat', squat), ('lunge', lunge)]:
            frames = [{'joints': standing}] + [{'joints': bent}] * 3 + [{'joints': standing}]
            self.assertEqual(gym.detect_exercise(frames), exercise)

    def test_squat_from_one_visible_side(self):
        frames = [frame(170)] + [frame(90)] * 3 + [frame(170)]
        self.assertEqual(gym.detect_exercise(frames), 'squat')

    def test_frontal_squat_with_projected_straight_knees(self):
        def pose(height):
            joints = {}
            for side, x in [('left', 0), ('right', 0.3)]:
                joints.update({side + 'Shoulder': [x, height + 1],
                               side + 'Hip': [x, height],
                               side + 'Knee': [x, height / 2],
                               side + 'Ankle': [x, 0]})
            return {'joints': joints}
        frames = [pose(2)] * 3 + [pose(1.2)] * 3 + [pose(2)] * 3
        self.assertEqual(gym.analyze(frames, 'squat')[2], 0)
        self.assertEqual(gym.squat_height_cycles(frames), 1)
        self.assertEqual(gym.detect_exercise(frames), 'squat')

    def test_form_feedback_distinguishes_alignment_and_missing_pose(self):
        straight = {'leftShoulder': [0, 0], 'leftHip': [1, 0], 'leftAnkle': [2, 0]}
        bent = dict(straight, leftHip=[1, 1])
        self.assertIn('Good observed cue', gym.form_feedback([{'joints': straight}] * 5, 'pushup')[0])
        self.assertIn('Needs attention', gym.form_feedback([{'joints': bent}] * 5, 'pushup')[0])
        self.assertIn('Unclear', gym.form_feedback([{'joints': {}}] * 5, 'pushup')[0])

    def test_catalog_cycles_and_holds(self):
        for name, rule in gym.EXERCISES.items():
            with self.subTest(exercise=name):
                self.assertEqual(len(rule['parts']), 3)
                self.assertLess(rule['bent'], rule['extended'])
                if rule.get('hold'):
                    self.assertEqual(gym.observed_hold([{'joints': {}}], rule, 5), 0)
                    continue
                def pose(degrees):
                    joints = frame(degrees)['joints']
                    return {'joints': dict(zip(
                        ('left' + part for part in rule['parts']),
                        (joints['leftHip'], joints['leftKnee'], joints['leftAnkle'])
                    ))}
                frames = [pose(rule['extended'] + 1), pose(rule['bent'] - 1),
                          pose(rule['extended'] + 1)]
                self.assertEqual(gym.analyze(frames, name)[2], 1)

    def test_missing_pose_breaks_cycle(self):
        frames = [frame(170), frame(90), {'joints': {}}, frame(170)]
        self.assertEqual(gym.analyze(frames)[2], 0)

    def test_incomplete_cycle_does_not_count(self):
        self.assertEqual(gym.analyze(map(frame, [90, 170, 90]))[2], 0)

    def test_degenerate_joint_is_ignored(self):
        self.assertIsNone(gym.angle([0, 0], [0, 0], [1, 0]))


if __name__ == '__main__':
    unittest.main()
