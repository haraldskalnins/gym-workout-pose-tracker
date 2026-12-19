"""MediaPipe pose extraction for Windows and Linux.

The output uses Gym Studio's joint names and coordinate conventions so the
same recognition, repetition and form analysis runs on each platform.
"""
import argparse
import hashlib
import math
import sys
from pathlib import Path
import tempfile
from urllib.request import urlretrieve

MODEL = Path(__file__).resolve().parent / '.models' / 'pose_landmarker_full.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
             'pose_landmarker_full/float16/1/pose_landmarker_full.task')
MODEL_SHA256 = '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1'
JOINTS = {
    'nose': 0, 'leftShoulder': 11, 'rightShoulder': 12,
    'leftElbow': 13, 'rightElbow': 14, 'leftWrist': 15, 'rightWrist': 16,
    'leftHip': 23, 'rightHip': 24, 'leftKnee': 25, 'rightKnee': 26,
    'leftAnkle': 27, 'rightAnkle': 28,
}


def install_model():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if MODEL.is_file() and hashlib.sha256(MODEL.read_bytes()).hexdigest() == MODEL_SHA256:
        return MODEL
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        download = Path(tmp) / MODEL.name
        urlretrieve(MODEL_URL, str(download))
        if hashlib.sha256(download.read_bytes()).hexdigest() != MODEL_SHA256:
            raise OSError('Downloaded pose model failed its SHA-256 integrity check.')
        download.replace(MODEL)
    return MODEL


def dependencies():
    try:
        import cv2
        import mediapipe as mp
    except ImportError as error:
        raise OSError('Install the Windows/Linux dependencies: python -m pip install -r requirements-portable.txt') from error
    if not MODEL.is_file():
        raise OSError('Pose model missing. Run python portable_pose.py --setup once.')
    return cv2, mp


def convert_result(result, width, height, time):
    """Convert MediaPipe image and world landmarks to the common frame format."""
    joints, joints3d = {}, {}
    if not result.pose_landmarks:
        return {'time': time, 'joints': joints, 'joints3d': joints3d}
    points = result.pose_landmarks[0]
    world = result.pose_world_landmarks[0] if result.pose_world_landmarks else []
    scale = max(width, height)
    for name, index in JOINTS.items():
        if index >= len(points):
            continue
        point = points[index]
        confidence = min(point.visibility if point.visibility is not None else 1,
                         point.presence if point.presence is not None else 1)
        if confidence < 0.3 or not all(math.isfinite(v) for v in (point.x, point.y, confidence)):
            continue
        joints[name] = [float(point.x * width / scale),
                        float((1 - point.y) * height / scale), float(confidence)]
        if index < len(world):
            p = world[index]
            if all(math.isfinite(v) for v in (p.x, p.y, p.z)):
                joints3d[name] = [float(p.x), float(-p.y), float(-p.z)]
    # MediaPipe has no neck/root landmark. Derive their midpoints.
    for name, left, right in [('neck', 'leftShoulder', 'rightShoulder'),
                              ('root', 'leftHip', 'rightHip')]:
        if left in joints and right in joints:
            a, b = joints[left], joints[right]
            joints[name] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2])]
        if left in joints3d and right in joints3d:
            joints3d[name] = [(a + b) / 2 for a, b in zip(joints3d[left], joints3d[right])]
    return {'time': time, 'joints': joints, 'joints3d': joints3d}


def landmarker(mp, mode, gpu=False):
    delegate = mp.tasks.BaseOptions.Delegate.GPU if gpu else mp.tasks.BaseOptions.Delegate.CPU
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL), delegate=delegate),
        running_mode=mode, num_poses=1)
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def extract_frames(video, fps, progress=None):
    if sys.platform in ('linux', 'win32'):
        try:
            return _extract_frames(video, fps, progress, gpu=True)
        except (RuntimeError, ValueError, OSError):
            pass
    return _extract_frames(video, fps, progress, gpu=False)


def _extract_frames(video, fps, progress, gpu):
    cv2, mp = dependencies()
    capture = cv2.VideoCapture(str(video), cv2.CAP_ANY,
                               [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise OSError('Unable to open video. Try an MP4 encoded with H.264.')
    try:
        rate = capture.get(cv2.CAP_PROP_FPS)
        rate = rate if math.isfinite(rate) and rate > 0 else 30
        duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / rate
        duration = duration if math.isfinite(duration) and duration > 0 else None
        frames = []
        next_time = 0
        last_time = -1
        last_ms = -1
        index = 0
        with landmarker(mp, mp.tasks.vision.RunningMode.VIDEO, gpu) as detector:
            while True:
                if not capture.grab():
                    break
                time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(time) or time < 0 or time <= last_time:
                    time = max(0, index / rate, last_time + 1 / rate)
                last_time = time
                index += 1
                if time + 1e-6 < next_time:
                    continue
                ok, image = capture.retrieve()
                if not ok:
                    break
                while next_time <= time + 1e-6:
                    next_time += 1 / fps
                last_ms = max(last_ms + 1, round(time * 1000))
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(mp_image, last_ms)
                frame = convert_result(result, image.shape[1], image.shape[0], time)
                frame['backend'] = 'MediaPipe GPU' if gpu else 'MediaPipe CPU'
                frames.append(frame)
                if progress:
                    progress(time, duration, len(frames))
        if not frames:
            raise OSError('No video frames could be decoded.')
        return frames
    finally:
        capture.release()


def extract_image(image_path):
    if sys.platform in ('linux', 'win32'):
        try:
            return _extract_image(image_path, gpu=True)
        except (RuntimeError, ValueError, OSError):
            pass
    return _extract_image(image_path, gpu=False)


def _extract_image(image_path, gpu):
    _, mp = dependencies()
    image = mp.Image.create_from_file(str(image_path))
    with landmarker(mp, mp.tasks.vision.RunningMode.IMAGE, gpu) as detector:
        frame = convert_result(detector.detect(image), image.width, image.height, 0)
        frame['backend'] = 'MediaPipe GPU' if gpu else 'MediaPipe CPU'
        return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup', action='store_true', required=True, help='Download and verify the pose model')
    parser.parse_args()
    print(f'Pose model ready: {install_model()}')
