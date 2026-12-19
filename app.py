#!/usr/bin/env python3
"""Local browser interface for the gym analyzer."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.parse import parse_qs, urlsplit
import webbrowser

import gym
import classifier

WEB = Path(__file__).resolve().parent / 'web'
MAX_UPLOAD = 250 * 1024 * 1024


def pose_report(frames, fps):
    """Provide a useful joint review when exercise identity remains unclear."""
    visible = [frame for frame in frames if frame.get('joints') or frame.get('joints3d')]
    if not visible:
        return {'error': 'No body joints detected. Try a clip with your whole body visible.'}
    measurements = []
    timeline = []
    best = None
    for name, parts in (
        ('knee', ('Hip', 'Knee', 'Ankle')),
        ('hip', ('Shoulder', 'Hip', 'Knee')),
        ('elbow', ('Shoulder', 'Elbow', 'Wrist')),
        ('shoulder', ('Hip', 'Shoulder', 'Elbow')),
    ):
        series = [{'time': frame.get('time', i / fps),
                   'angle': min(gym.frame_angles(frame, parts), default=None)}
                  for i, frame in enumerate(frames)]
        values = [point['angle'] for point in series if point['angle'] is not None]
        if values:
            measurements.append({'joint': name, 'min': min(values), 'max': max(values),
                                 'usable': len(values)})
            if best is None or len(values) > best['usable']:
                best = measurements[-1]
                timeline = series
    preview_frame = max(visible, key=lambda frame: len(frame['joints']) + len(frame.get('joints3d', {})))
    return {
        'exercise': 'pose-review', 'automatic': True, 'uncertain': False, 'mode': 'pose',
        'rep_method': 'pose', 'frames': len(frames), 'usable': len(visible),
        'reps': None, 'hold': None, 'lowest': best['min'] if best else None,
        'joint': best['joint'] if best else 'body', 'checks': [], 'score': None,
        'feedback': ['Observed body pose extracted successfully.',
                     'Unclear: exercise identity could not be established from the visible pose.'],
        'guidance': ['Select the intended exercise to assess its specific form cues.',
                     'Keep the camera steady with the relevant joints visible.'],
        'measurements': measurements, 'timeline': timeline,
        'preview': preview_frame['joints'], 'preview3d': preview_frame.get('joints3d', {}),
        'bones': gym.BONES, 'alternatives': [], 'rep_details': [],
        'frames3d': sum(bool(frame.get('joints3d')) for frame in frames),
        'measurement_space': frames[0].get('angle_space', '2D') if frames else '2D',
    }


def report(frames, selection, fps, examples=None):
    frames = gym.measurement_frames(frames)
    ranked = gym.rank_exercises(frames) if selection == 'auto' else []
    learned = classifier.predict(frames, examples if examples is not None else classifier.load_examples()) if selection == 'auto' else None
    if learned not in gym.EXERCISES:
        learned = None
    exercise = (learned or (ranked[0][0] if ranked else None)) if selection == 'auto' else selection
    if exercise is None:
        return pose_report(frames, fps)
    uncertain = bool(learned or ranked and (ranked[0][2] < 2 or (not ranked[0][3] and not gym.EXERCISES[exercise].get('hold')) or
                                 (len(ranked) > 1 and ranked[0][1] <= ranked[1][1] * 1.5)))
    segments = []
    total, valid, reps, lowest, preview = gym.analyze(frames, exercise, segments)
    if not valid:
        review = pose_report(frames, fps)
        if 'error' not in review:
            review['guidance'].insert(0, f'The joints needed for {exercise.replace("-", " ")} were not visible enough. Try a different camera view.')
        return review
    rule = gym.EXERCISES[exercise]
    # A manually selected exercise can be a sustained position rather than
    # a failed repetition. Use the corresponding hold rules when visible.
    variant = rule.get('hold_variant')
    if selection != 'auto' and not reps and variant and any(
            match[0] == variant for match in gym.static_matches(frames)):
        return report(frames, variant, fps)
    height_based = exercise == 'squat' and not reps and gym.squat_height_cycles(frames, segments)
    if height_based:
        reps = height_based
    timeline = [
        {'time': frame.get('time', i / fps),
         'angle': min(gym.frame_angles(frame, rule['parts']), default=None)}
        for i, frame in enumerate(frames)
    ]
    measurements = []
    for side in ('left', 'right'):
        values = [value for frame in frames for value in gym.frame_angles(frame, rule['parts'], (side,))]
        if values:
            measurements.append({'joint': side + ' ' + rule['joint'],
                                 'min': min(values), 'max': max(values), 'usable': len(values)})
    checks = gym.form_checks(frames, exercise)
    measured = [check['fraction'] for check in checks if check['fraction'] is not None]
    score = round(100 * sum(measured) / len(measured)) if measured and valid / total >= 0.6 else None
    feedback = gym.form_feedback(frames, exercise)
    if height_based:
        score = None
        feedback = ['Unclear: projected knee angles depend on the camera view.',
                    'Good observed cue: hip lowering and return detected.']
        checks = []
    elif not rule.get('hold'):
        angles = [point['angle'] for point in timeline if point['angle'] is not None]
        if valid / total >= 0.6:
            feedback.insert(0, 'Good observed cue: flexion target reached.' if min(angles) <= rule['bent']
                            else f"Needs attention: review {rule['joint']} flexion range.")
            feedback.insert(0, 'Good observed cue: extension target reached.' if max(angles) >= rule['extended']
                            else f"Needs attention: review {rule['joint']} extension range.")
            feedback.insert(0, 'Good observed cue: complete angle cycle detected.' if reps else
                            'Needs attention: no complete angle cycle detected.')
        else:
            feedback.insert(0, 'Unclear: too few usable frames to assess movement range.')
    if rule.get('hold'):
        seconds = gym.observed_hold(frames, rule, fps)
        feedback.insert(0, f'Observed target position for approximately {seconds:.1f} seconds.')
        if seconds == 0:
            feedback.insert(0, 'Needs attention: target hold angle was not observed.')
    rep_details = []
    if not rule.get('hold'):
        for index, (start, end) in enumerate(segments, 1):
            segment = frames[start:end + 1]
            values = [value for frame in segment for value in gym.frame_angles(frame, rule['parts'])]
            checks_for_rep = gym.form_checks(segment, exercise)
            measured_rep = [check['fraction'] for check in checks_for_rep if check['fraction'] is not None]
            rep_details.append({
                'number': index, 'start': frames[start].get('time', start / fps),
                'end': frames[end].get('time', end / fps),
                'min': min(values) if values and not height_based else None, 'max': max(values) if values and not height_based else None,
                'score': round(100 * sum(measured_rep) / len(measured_rep)) if measured_rep and not uncertain and not height_based else None,
                'feedback': [check['advice'] for check in checks_for_rep
                             if check['fraction'] is not None and check['fraction'] < 0.9] if not uncertain and not height_based else [],
            })
    count3d = sum(bool(frame.get('joints3d')) for frame in frames)
    if uncertain:
        score = None
    return {
        'alternatives': [match[0] for match in ranked if match[0] != exercise][:3],
        'learned': bool(learned), 'rep_details': rep_details,
        'frames3d': count3d, 'measurement_space': frames[0]['angle_space'],
        'recognition': [{'exercise': name, 'rank': index + 1,
                         'pose_votes': votes, 'cycles': cycles}
                        for index, (name, _, votes, cycles) in enumerate(ranked[:4])],
        'uncertain': uncertain,
        'exercise': exercise, 'mode': 'hold' if rule.get('hold') else 'movement', 'rep_method': 'hip-height' if height_based else 'joint-angle', 'automatic': selection == 'auto', 'frames': total,
        'usable': valid, 'reps': None if rule.get('hold') else reps,
        'hold': gym.observed_hold(frames, rule, fps) if rule.get('hold') else None,
        'lowest': lowest, 'joint': rule['joint'], 'target': rule['bent'],
        'feedback': feedback, 'checks': checks, 'score': score, 'guidance': rule.get('guidance', []),
        'source': rule.get('source'), 'timeline': timeline, 'measurements': measurements,
        'preview': preview, 'bones': gym.BONES,
        'preview3d': next((frame.get('joints3d', {}) for frame in frames if frame['joints'] is preview), {}),
    }


class Handler(BaseHTTPRequestHandler):
    # Keep only the latest clip's pose measurements in memory.
    cached_pose = None

    def send_data(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def json(self, data, status=200):
        self.send_data(json.dumps(data).encode(), 'application/json', status)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/exercises':
            self.json(gym.EXERCISES)
        elif path == '/api/training':
            self.json({'examples': len(classifier.load_examples())})
        elif path == '/':
            self.send_data((WEB / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path not in ('/api/analyze', '/api/report', '/api/train', '/api/live'):
            self.send_error(404)
            return
        if self.headers.get('X-Gym-Local') != '1':
            self.json({'error': 'Invalid request.'}, 403)
            return
        params = parse_qs(url.query)
        selection = params.get('exercise', ['auto'])[0]
        if selection != 'auto' and selection not in gym.EXERCISES:
            self.json({'error': 'Unknown exercise.'}, 400)
            return
        if url.path in ('/api/report', '/api/train'):
            cached = Handler.cached_pose
            if cached is None or params.get('token', [''])[0] != cached[0]:
                self.json({'error': 'Pose cache expired. Analyze the video again.', 'expired': True}, 409)
                return
            token, frames, fps = cached
            if url.path == '/api/train':
                if selection == 'auto':
                    self.json({'error': 'Choose the correct exercise label first.'}, 400)
                else:
                    try:
                        self.json({'examples': classifier.add_example(frames, selection)})
                    except (ValueError, OSError) as error:
                        self.json({'error': str(error)}, 400)
            else:
                self.json(dict(report(frames, selection, fps), token=token))
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            fps = float(params.get('fps', ['5'])[0])
        except ValueError:
            self.json({'error': 'Invalid upload parameters.'}, 400)
            return
        if not (0 < size <= MAX_UPLOAD and 1 <= fps <= 15):
            self.json({'error': 'Choose a video under 250 MB and a sample rate from 1 to 15.'}, 400)
            return
        if url.path == '/api/live':
            if size > 2 * 1024 * 1024:
                self.json({'error': 'Camera snapshot too large.'}, 400)
                return
            try:
                with tempfile.TemporaryDirectory(prefix='gym-live-') as tmp:
                    image = Path(tmp) / 'frame.jpg'
                    image.write_bytes(self.rfile.read(size))
                    frame = gym.extract_image(image)
                token = params.get('token', [''])[0]
                cached = Handler.cached_pose
                if cached is None or token != cached[0]:
                    token = secrets.token_urlsafe(24)
                    frames = []
                else:
                    frames = cached[1].copy()
                now = time.monotonic()
                frame['clock'] = frames[0]['clock'] if frames else now
                frame['time'] = now - frame['clock']
                frames.append(frame)
                # Bound camera sessions to the most recent 600 samples.
                frames = frames[-600:]
                effective_fps = (len(frames) - 1) / max(0.001, frames[-1]['time'] - frames[0]['time']) if len(frames) > 1 else fps
                Handler.cached_pose = (token, frames, effective_fps)
                result = report(frames, selection, effective_fps)
                if 'error' not in result:
                    result['preview'] = frame['joints']
                    result['preview3d'] = frame.get('joints3d', {})
                    if result['exercise'] in gym.EXERCISES and not result['uncertain']:
                        recent = gym.measurement_frames(frames[-5:])
                        checks = gym.form_checks(recent, result['exercise'])
                        result['live_feedback'] = [check['advice'] for check in checks
                                                   if check['fraction'] is not None and check['fraction'] < 0.9]
                        if not result['live_feedback'] and any(check['fraction'] is not None for check in checks):
                            result['live_feedback'] = ['Recent measured alignment cues are within target.']
                self.json(dict(result, token=token))
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                self.json({'error': f'Camera analysis failed: {error}'}, 500)
            return
        suffix = params.get('suffix', ['.mov'])[0].lower()
        if suffix not in ('.mov', '.mp4', '.m4v', '.avi', '.mkv'):
            suffix = '.mov'
        try:
            with tempfile.TemporaryDirectory(prefix='gym-upload-') as tmp:
                video = Path(tmp) / ('clip' + suffix)
                with video.open('wb') as output:
                    remaining = size
                    while remaining:
                        block = self.rfile.read(min(remaining, 1024 * 1024))
                        if not block:
                            raise ValueError('Upload interrupted.')
                        output.write(block)
                        remaining -= len(block)
                frames = gym.extract_frames(video, fps)
                token = secrets.token_urlsafe(24)
                Handler.cached_pose = (token, frames, fps)
                self.json(dict(report(frames, selection, fps), token=token))
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            self.json({'error': f'Video analysis failed: {error}'}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as error:
        parser.exit(1, f'Could not start local app: {error}\n')
    with server:
        url = f'http://127.0.0.1:{server.server_port}'
        print(f'Gym Studio running at {url}', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
