"""Small local nearest-neighbor classifier trained from confirmed pose clips."""
import json
import math
from pathlib import Path
from statistics import median
import tempfile
import threading

import gym

TRAINING_PATH = Path(__file__).with_name('.gym-training.json')
_lock = threading.Lock()


def features(frames):
    frames = gym.measurement_frames(frames)
    vector = {}
    groups = {
        'knee': ('Hip', 'Knee', 'Ankle'),
        'hip': ('Shoulder', 'Hip', 'Knee'),
        'elbow': ('Shoulder', 'Elbow', 'Wrist'),
        'shoulder': ('Hip', 'Shoulder', 'Elbow'),
        'body': ('Shoulder', 'Hip', 'Ankle'),
    }
    for name, parts in groups.items():
        values = sorted(min(angles) / 180 for frame in frames
                        for angles in [gym.frame_angles(frame, parts)] if angles)
        if len(values) >= max(2, len(frames) * 0.4):
            vector[name + ':low'] = values[int((len(values) - 1) * 0.1)]
            vector[name + ':median'] = median(values)
            vector[name + ':high'] = values[int((len(values) - 1) * 0.9)]
    geometry = [gym.pose_features(frame['joints'], side) for frame in frames
                for side in ('left', 'right')]
    for key in ('torso_upright', 'body_horizontal', 'stance_width', 'hip_height'):
        values = [pose[key] for pose in geometry if key in pose]
        if values:
            vector[key] = max(-1, min(2, median(values))) / 2
    return vector


def load_examples(path=TRAINING_PATH):
    if not path.exists():
        return []
    return json.loads(path.read_text())


def add_example(frames, label, path=TRAINING_PATH):
    vector = features(frames)
    if len(vector) < 6:
        raise ValueError('Not enough visible joints to learn from this clip.')
    with _lock:
        examples = load_examples(path)
        # Repeated clicks on the same extracted clip are not independent samples.
        if {'label': label, 'features': vector} not in examples:
            examples.append({'label': label, 'features': vector})
            with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as output:
                json.dump(examples, output)
                temporary = Path(output.name)
            temporary.replace(path)
        return len(examples)


def predict(frames, examples):
    """Require two distinct examples of a label and a close feature match."""
    if len(examples) < 2:
        return None
    vector = features(frames)
    distances = {}
    for example in examples:
        reference = example['features']
        shared = vector.keys() & reference.keys()
        if len(shared) < 6:
            continue
        distance = math.sqrt(sum((vector[key] - reference[key]) ** 2 for key in shared) / len(shared))
        distances.setdefault(example['label'], []).append(distance)
    ranked = sorted((median(sorted(values)[:2]), label)
                    for label, values in distances.items() if len(values) >= 2)
    if not ranked or ranked[0][0] > 0.12:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.025:
        return None
    return ranked[0][1]


def main():
    """Train from folders named after exercise keys, each containing labeled videos."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--fps', type=float, default=5)
    args = parser.parse_args()
    if not args.dataset.is_dir() or not 1 <= args.fps <= 15:
        parser.error('Choose an existing dataset directory and a sample rate from 1 to 15.')
    total = 0
    for folder in sorted(args.dataset.iterdir()):
        if not folder.is_dir() or folder.name not in gym.EXERCISES:
            continue
        for video in sorted(folder.iterdir()):
            if video.suffix.lower() not in ('.mov', '.mp4', '.m4v', '.avi', '.mkv'):
                continue
            frames = gym.extract_frames(video, args.fps)
            total = add_example(frames, folder.name)
            print(f'{video.name}: {total} stored examples', flush=True)
    if not total:
        parser.exit(1, 'No labeled videos found. Use exercise-name subfolders.\n')


if __name__ == '__main__':
    main()
