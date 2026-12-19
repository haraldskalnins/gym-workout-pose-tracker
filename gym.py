#!/usr/bin/env python3
"""Analyze exercise video using local pose estimation."""
import argparse
import hashlib
import math
import os
from statistics import median
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import json
import yaml

ROOT = Path(__file__).resolve().parent
EXERCISES = yaml.safe_load((ROOT / "exercises.yaml").read_text(encoding='utf-8'))
BONES = [("nose", "neck"), ("neck", "root"),
         ("neck", "leftShoulder"), ("leftShoulder", "leftElbow"), ("leftElbow", "leftWrist"),
         ("neck", "rightShoulder"), ("rightShoulder", "rightElbow"), ("rightElbow", "rightWrist"),
         ("root", "leftHip"), ("leftHip", "leftKnee"), ("leftKnee", "leftAnkle"),
         ("root", "rightHip"), ("rightHip", "rightKnee"), ("rightKnee", "rightAnkle")]


def angle(a, b, c):
    first = (a[0] - b[0], a[1] - b[1])
    second = (c[0] - b[0], c[1] - b[1])
    if math.hypot(*first) * math.hypot(*second) < 1e-8:
        return None
    return math.degrees(abs(math.atan2(first[0] * second[1] - first[1] * second[0],
                                       first[0] * second[0] + first[1] * second[1])))


def joint_angles(joints, parts):
    angles = []
    for side in ("left", "right"):
        names = [side + part for part in parts]
        if all(name in joints for name in names):
            value = angle(*(joints[name] for name in names))
            if value is not None:
                angles.append(value)
    return angles


def angle3d(a, b, c):
    first = tuple(a[i] - b[i] for i in range(3))
    second = tuple(c[i] - b[i] for i in range(3))
    length = math.hypot(*first) * math.hypot(*second)
    if length < 1e-8:
        return None
    cosine = sum(x * y for x, y in zip(first, second)) / length
    return math.degrees(math.acos(max(-1, min(1, cosine))))


def frame_angles(frame, parts, sides=("left", "right")):
    """Prefer estimated 3D joint angles when the triplet is available."""
    values = []
    mode = frame.get('angle_space')
    sources = [('joints3d', angle3d)] if mode == '3D' else [('joints', angle)] if mode == '2D' else [('joints3d', angle3d), ('joints', angle)]
    for side in sides:
        names = [side + part for part in parts]
        for key, measure in sources:
            joints = frame.get(key, {})
            if all(name in joints for name in names):
                value = measure(*(joints[name] for name in names))
                if value is not None:
                    values.append(value)
                    break
    return values


def measurement_frames(frames):
    """Use one coordinate space per clip to avoid artificial angle jumps."""
    spatial = sum(bool(frame.get('joints3d')) for frame in frames)
    mode = '3D' if frames and spatial / len(frames) >= 0.6 else '2D'
    return [dict(frame, angle_space=mode) for frame in frames]


def knee_angle(joints):
    return min(joint_angles(joints, ("Hip", "Knee", "Ankle")), default=None)


def skeleton_svg(joints, path):
    def position(point):
        return point[0] * 600, (1 - point[1]) * 600
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 600">',
             '<rect width="600" height="600" fill="#111827"/>']
    for a, b in BONES:
        if a in joints and b in joints:
            x1, y1 = position(joints[a])
            x2, y2 = position(joints[b])
            lines.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#38bdf8" stroke-width="5"/>')
    for point in joints.values():
        x, y = position(point)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#fbbf24"/>')
    lines.append('</svg>')
    path.write_text('\n'.join(lines) + '\n')


def analyze(frames, exercise="squat", segments=None):
    rule = EXERCISES[exercise]
    extended, bent = rule['extended'], rule['bent']
    frames_seen = valid = reps = 0
    phase = 'unknown'
    start_phase = None
    start_index = None
    lowest = None
    preview = None
    for frame in frames:
        frames_seen += 1
        joints = frame['joints']
        knee = min(frame_angles(frame, rule['parts']), default=None)
        if knee is None:
            # Do not count a repetition across an unobserved section.
            phase = 'unknown'
            start_phase = None
            start_index = None
            continue
        valid += 1
        if lowest is None or knee < lowest:
            lowest, preview = knee, joints
        endpoint = 'up' if knee >= extended else 'down' if knee <= bent else None
        if endpoint is None:
            continue
        if start_phase is None:
            if endpoint == 'down' and not rule.get('either_start'):
                continue
            start_phase = endpoint
        elif endpoint == start_phase and phase != start_phase:
            reps += 1
            if segments is not None:
                segments.append((start_index, frames_seen - 1))
        if endpoint == start_phase:
            start_index = frames_seen - 1
        phase = endpoint
    return frames_seen, valid, reps, lowest, preview


def stance_width(joints):
    """Projected ankle spacing relative to leg length, independent of image scale."""
    lengths = []
    for side in ('left', 'right'):
        names = [side + part for part in ('Hip', 'Knee', 'Ankle')]
        if not all(name in joints for name in names):
            return None
        hip, knee, ankle = (joints[name][:2] for name in names)
        lengths.append(math.dist(hip, knee) + math.dist(knee, ankle))
    length = sum(lengths) / 2
    if length <= 0:
        return None
    return math.dist(joints['leftAnkle'][:2], joints['rightAnkle'][:2]) / length


def squat_height_cycles(frames, segments=None):
    """Estimate squat cycles from hip lowering when frontal knee angles are unreliable."""
    heights = []
    for frame in frames:
        joints = frame['joints']
        samples = []
        for side in ('left', 'right'):
            names = [side + part for part in ('Shoulder', 'Hip', 'Ankle')]
            if not all(name in joints for name in names):
                continue
            shoulder, hip, ankle = (joints[name][:2] for name in names)
            torso = math.dist(shoulder, hip)
            if torso > 0 and shoulder[1] > hip[1] and hip[1] > ankle[1]:
                samples.append((hip[1] - ankle[1]) / torso)
        heights.append(median(samples) if samples else None)
    visible = sorted(value for value in heights if value is not None)
    if len(visible) < max(5, len(frames) * 0.6):
        return 0
    standing = visible[int((len(visible) - 1) * 0.9)]
    if standing < 1:
        return 0
    phase = None
    reps = 0
    start = None
    for index, height in enumerate(heights):
        if height is None:
            phase = None
            start = None
        elif height >= standing * 0.9:
            if phase == 'down':
                reps += 1
                if segments is not None:
                    segments.append((start, index))
            phase = 'up'
            start = index
        elif height <= standing * 0.7 and phase == 'up':
            phase = 'down'
    return reps


def pose_features(joints, side):
    """Projected posture features for configurable static-pose rules."""
    points = {part: joints.get(side + part) for part in
              ('Shoulder', 'Hip', 'Knee', 'Ankle', 'Elbow', 'Wrist')}
    features = {}
    for key, parts in {
        'knee': ('Hip', 'Knee', 'Ankle'), 'hip': ('Shoulder', 'Hip', 'Knee'),
        'elbow': ('Shoulder', 'Elbow', 'Wrist'), 'shoulder': ('Hip', 'Shoulder', 'Elbow'),
        'body': ('Shoulder', 'Hip', 'Ankle')
    }.items():
        if all(points[part] is not None for part in parts):
            value = angle(*(points[part] for part in parts))
            if value is not None:
                features[key] = value
    shoulder, hip, ankle = (points[part] for part in ('Shoulder', 'Hip', 'Ankle'))
    if shoulder is not None and hip is not None:
        torso = math.dist(shoulder[:2], hip[:2])
        if torso > 0:
            features['torso_upright'] = (shoulder[1] - hip[1]) / torso
            for key, part in [('wrist_height', 'Wrist'), ('elbow_height', 'Elbow')]:
                if points[part] is not None:
                    features[key] = (points[part][1] - shoulder[1]) / torso
            if ankle is not None:
                features['hip_height'] = (hip[1] - ankle[1]) / torso
                length = math.dist(shoulder[:2], ankle[:2])
                if length > 0:
                    features['body_horizontal'] = abs(shoulder[0] - ankle[0]) / length
    width = stance_width(joints)
    if width is not None:
        features['stance_width'] = width
    return features


def static_matches(frames):
    """Find sustained postures, using the same-side geometry in each frame."""
    candidates = []
    if not frames:
        return candidates
    features = []
    for frame in frames:
        sides = []
        for side in ('left', 'right'):
            data = pose_features(frame['joints'], side)
            for key, parts in {
                'knee': ('Hip', 'Knee', 'Ankle'), 'hip': ('Shoulder', 'Hip', 'Knee'),
                'elbow': ('Shoulder', 'Elbow', 'Wrist'), 'shoulder': ('Hip', 'Shoulder', 'Elbow'),
                'body': ('Shoulder', 'Hip', 'Ankle')
            }.items():
                values = frame_angles(frame, parts, (side,))
                if values:
                    data[key] = values[0]
            sides.append(data)
        features.append(sides)
    for name, rule in EXERCISES.items():
        conditions = rule.get('pose')
        if not conditions:
            continue
        matching = 0
        for sides in features:
            if any(all((key in side and limits[0] <= side[key] <= limits[1]) or
                       (key not in side and key in rule.get('optional_pose_features', []))
                       for key, limits in conditions.items()) for side in sides):
                matching += 1
        values = [value for frame in frames for value in
                  [min(frame_angles(frame, rule['parts']), default=None)]
                  if value is not None]
        if matching >= max(3, len(frames) * 0.6) and values:
            ordered = sorted(values)
            span = ordered[int((len(ordered) - 1) * 0.9)] - ordered[int((len(ordered) - 1) * 0.1)]
            if span <= 25:
                candidates.append((name, 1.5 + matching / len(frames), matching, 0))
    return candidates


def rank_exercises(frames):
    """Rank possible movements using pose context and observed motion."""
    votes = dict.fromkeys(('squat', 'lunge', 'pushup', 'curl', 'shoulder-press',
                          'deadlift', 'lateral-raise', 'bent-over-row'), 0)
    standing_widths = [
        width for frame in frames
        if min(frame_angles(frame, ('Hip', 'Knee', 'Ankle')), default=0) >= 145
        for width in [stance_width(frame['joints'])] if width is not None
    ]
    baseline = median(standing_widths) if standing_widths else None
    for frame in frames:
        joints = frame['joints']
        legs = frame_angles(frame, ('Hip', 'Knee', 'Ankle'))
        if legs and min(legs) <= 120:
            width = stance_width(joints)
            torso_visible = [side for side in ('left', 'right')
                             if side + 'Shoulder' in joints and side + 'Hip' in joints]
            upright = not torso_visible or any(
                joints[side + 'Shoulder'][1] > joints[side + 'Hip'][1]
                for side in torso_visible)
            if upright:
                if width is not None and width >= 0.65 and (baseline is None or width > baseline + 0.25):
                    votes['lunge'] += 1
                elif (len(legs) == 1 or max(legs) <= 135 or
                      (baseline is not None and width is not None and abs(width - baseline) <= 0.25)):
                    votes['squat'] += 1
                continue
        for side in ('left', 'right'):
            names = [side + part for part in ('Shoulder', 'Elbow', 'Wrist', 'Hip')]
            if not all(name in joints for name in names):
                continue
            shoulder, elbow, wrist, hip = (joints[name] for name in names)
            bend = angle(shoulder, elbow, wrist)
            upper_arm = angle(hip, shoulder, elbow)
            torso_x = abs(shoulder[0] - hip[0])
            torso_y = abs(shoulder[1] - hip[1])
            knee = joints.get(side + 'Knee')
            hip_bend = angle(shoulder, hip, knee) if knee is not None else None
            if bend is None or upper_arm is None:
                continue
            if (hip_bend is not None and hip_bend <= 100 and legs and min(legs) >= 140
                    and shoulder[1] >= hip[1] and bend >= 145
                    and wrist[1] < shoulder[1] and torso_x >= torso_y * 0.6):
                votes['deadlift'] += 1
            if torso_y > torso_x * 2 and bend >= 145 and 75 <= upper_arm <= 110:
                votes['lateral-raise'] += 1
            if bend > 110:
                continue
            if torso_x > torso_y * 2:
                if wrist[1] < hip[1] and elbow[1] >= shoulder[1] and hip_bend is not None and hip_bend < 135:
                    votes['bent-over-row'] += 1
                else:
                    votes['pushup'] += 1
            elif torso_y > torso_x * 2:
                if wrist[1] > shoulder[1] and elbow[1] >= shoulder[1] - torso_y * 0.5:
                    votes['shoulder-press'] += 1
                elif elbow[1] < shoulder[1] and wrist[1] < shoulder[1] and upper_arm <= 45:
                    votes['curl'] += 1
    # Frontal views can hide knee flexion; a stable stance plus repeated hip
    # lowering provides a second movement cue for squats.
    hip_cycles = squat_height_cycles(frames)
    if hip_cycles and baseline is not None and votes['lunge'] == 0:
        widths = [width for frame in frames for width in [stance_width(frame['joints'])]
                  if width is not None]
        if widths and median(abs(width - baseline) for width in widths) <= 0.25:
            votes['squat'] = max(votes['squat'], 3)
    ranked = []
    for name, count in votes.items():
        total, valid, reps, lowest, _ = analyze(frames, name)
        if name == 'squat':
            reps = max(reps, hip_cycles)
        # Partial movements still provide evidence. A static pose does not.
        rule = EXERCISES[name]
        values = [value for frame in frames
                  for value in [min(frame_angles(frame, rule['parts']), default=None)]
                  if value is not None]
        span = max(values) - min(values) if values else 0
        if not reps and (valid < 3 or span < (25 if count else 35)):
            continue
        # Normalize pose votes to clip length so lingering in a pose cannot
        # overwhelm repeated movement. A complete cycle with pose context is
        # stronger evidence than partial motion or an unsupported angle cycle.
        context = min(count / max(total, 1), 1)
        score = context + min(span / 180, 1) * 0.25
        if reps:
            score += (2 if count else 0.5) + min(reps, 3) * 0.5
        if name == 'squat' and hip_cycles and count:
            score += 1

        ranked.append((name, score, count, reps))
    ranked.extend(static_matches(frames))
    return sorted(ranked, key=lambda match: match[1], reverse=True)


def detect_exercise(frames):
    ranked = rank_exercises(frames)
    return ranked[0][0] if ranked else None


def form_checks(frames, exercise):
    """Assess configured projected joint-angle cues with coverage reporting."""
    results = []
    rule = EXERCISES[exercise]
    for check in rule.get('checks', []):
        values = []
        eligible = visible = 0
        for frame in frames:
            if check.get('phase') == 'extended':
                movement = frame_angles(frame, rule['parts'])
                if not movement or min(movement) < rule['extended']:
                    continue
            eligible += 1
            angles = frame_angles(frame, check['parts'])
            if angles:
                visible += 1
                values.extend(angles)
        result = {'name': check['name'], 'advice': check['advice'],
                  'visible': visible, 'eligible': eligible, 'fraction': None}
        if visible >= max(3, eligible * 0.6):
            passed = sum(check.get('min', 0) <= value <= check.get('max', 180)
                         for value in values)
            result['fraction'] = passed / len(values)
        results.append(result)
    return results


def form_feedback(frames, exercise):
    results = []
    for check in form_checks(frames, exercise):
        fraction = check['fraction']
        if fraction is None:
            results.append(f"Unclear: {check['name']} (insufficient visibility)")
        elif fraction >= 0.9:
            results.append(f"Good observed cue: {check['name']} ({fraction:.0%} of measured angles)")
        else:
            results.append(f"Needs attention: {check['advice']} ({1-fraction:.0%} outside target)")
    return results


def observed_hold(frames, rule, fps):
    matches = [
        rule['hold_min'] <= min(frame_angles(frame, rule['parts']), default=-1) <= rule.get('hold_max', 180)
        for frame in frames
    ]
    if frames and all('time' in frame for frame in frames):
        # Count only observed intervals; do not extend a hold across missing data.
        return sum(
            delta for index in range(1, len(frames))
            if matches[index - 1] and matches[index]
            for delta in [frames[index]['time'] - frames[index - 1]['time']]
            if 0 <= delta <= 3 / fps
        )
    return sum(matches) / fps


_bridge_lock = threading.Lock()


def pose_executable():
    with _bridge_lock:
        source = ROOT / 'src/pose.swift'
        system = os.uname()
        key = hashlib.sha256(source.read_bytes() + f'{system.release}:{system.machine}:optimized'.encode()).hexdigest()
        cache = ROOT / '.gym-cache'
        cache.mkdir(exist_ok=True)
        executable = cache / f'pose-{key}'
        if not executable.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                binary = Path(tmp) / 'pose'
                subprocess.run(['swiftc', '-O', '-module-cache-path', str(cache / 'modules'),
                                str(source), '-o', str(binary)],
                               check=True)
                binary.replace(executable)
        return executable


def extract_frames(video, fps, use_3d=True, progress=None):
    if sys.platform != 'darwin':
        import portable_pose
        frames = (portable_pose.extract_frames(video, fps, progress=progress) if progress
                  else portable_pose.extract_frames(video, fps))
        if not use_3d:
            for frame in frames:
                frame['joints3d'] = {}
        return frames
    executable = pose_executable()
    arguments = [str(executable), str(video.resolve()), str(fps)]
    if not use_3d:
        arguments.append('2d')
    process = subprocess.Popen(arguments,
                               stdout=subprocess.PIPE, text=True)
    frames = []
    duration = None
    try:
        for line in process.stdout:
            frame = json.loads(line)
            if 'duration' in frame:
                duration = frame['duration']
                continue
            frames.append(frame)
            if progress:
                progress(frame['time'], duration, len(frames))
    finally:
        process.stdout.close()
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, str(executable))
    return frames


def extract_image(image_path):
    if sys.platform != 'darwin':
        import portable_pose
        return portable_pose.extract_image(image_path)
    result = subprocess.run([str(pose_executable()), str(image_path), 'image'],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path, help='Video file containing one person exercising')
    parser.add_argument('--exercise', choices=['auto'] + sorted(EXERCISES), default='auto')
    parser.add_argument('--fps', type=float, default=5, help='Frames analyzed per second (default: 5)')
    parser.add_argument('--preview', type=Path, default=Path('skeleton.svg'), help='Skeleton preview output')
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error('--fps must be a positive finite number')
    if not args.video.is_file():
        parser.error('video file does not exist')
    frames = measurement_frames(extract_frames(args.video, args.fps))
    exercise = detect_exercise(frames) if args.exercise == 'auto' else args.exercise
    if exercise is None:
        print('Exercise unclear. Specify --exercise to select it manually.')
        return 1
    if args.exercise == 'auto':
        print(f'Closest exercise match: {exercise} (experimental, unverified)')
    args.exercise = exercise
    total, valid, reps, lowest, preview = analyze(frames, exercise)
    joint = EXERCISES[args.exercise]['joint']
    height_based = exercise == 'squat' and not reps and squat_height_cycles(frames)
    if height_based:
        reps = height_based
        print('Repetition estimate uses hip lowering because knee angles are inconclusive.')
    print(f'Analyzed frames: {total}; usable {joint} frames: {valid}')
    if not valid:
        print('No usable joints detected. Film one person with their full body visible.')
        return 1
    rule = EXERCISES[exercise]
    if rule.get('hold'):
        print(f'Observed hold in target: approximately {observed_hold(frames, rule, args.fps):.1f} seconds')
    else:
        print(f'Possible {args.exercise} repetitions: {reps}')
    print(f'Smallest observed {joint} angle: {lowest:.0f}°')
    if not rule.get('hold') and not height_based:
        threshold = EXERCISES[args.exercise]['bent']
        print(f'Range cue: {joint} bend {"reached" if lowest <= threshold else "did not reach"} {threshold}° or less.')
        print('Good observed cue: full angle cycle detected.' if reps else
              'Needs attention: no complete angle cycle detected; check range and visibility.')
    for feedback in form_feedback(frames, exercise):
        print(feedback)
    for cue in EXERCISES[args.exercise].get('guidance', []):
        print(f'Coaching guidance (not assessed): {cue}')
    print('Exercise and form are not verified; camera angle and occlusion affect these estimates.')
    skeleton_svg(preview, args.preview)
    print(f'Skeleton preview: {args.preview}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        sys.exit(f'Error: {error}')
