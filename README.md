# Gym Studio

Analyze a video of one person exercising on macOS or Windows. Apple Vision on macOS and MediaPipe on Windows estimate 2D and 3D joints locally; Python counts possible repetitions and reports experimental form cues. Linux can use the same MediaPipe backend where supported.

## App

### macOS

Run on macOS with Apple's command-line developer tools installed:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

### Windows (64-bit Intel/AMD)

Install 64-bit Python 3.12 from [python.org](https://www.python.org/downloads/windows/). In PowerShell, open the repository folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-portable.txt
.\.venv\Scripts\python.exe portable_pose.py --setup
.\.venv\Scripts\python.exe app.py
```

The one-time setup downloads and verifies Google's Pose Landmarker model. After setup, pose inference runs on the PC. The Windows application supports the same video upload, live camera, exercise catalog, form feedback, classifier training and workout logging features. 3D measurements come from MediaPipe world landmarks. Model results differ from Apple Vision, so validate the same exercises on Windows before comparing scores across platforms. The pinned dependencies target Windows x86-64; native Windows ARM is not verified.

The app opens in your browser at http://127.0.0.1:8765. Choose or drop a video, select automatic recognition or search the exercise catalog, and press Analyze video. Upload and pose analysis show their measured progress. The report includes estimated repetitions or hold time, joint visibility, a movement trace, a pose preview, measured alignment checks, and suggested adjustments. Click the movement trace to seek in the video. Toggle the skeleton overlay to see estimated joints over the original media as it plays.

Session reports and workout sets are stored locally in `.gym-sessions.sqlite3`. Existing browser history and workout logs are imported on first launch in the same browser and port. Use Review in the session history to reopen a saved report, or export it as JSON. Uploaded media files are still temporary, so reopening a saved report shows its analysis and pose preview without the original video.

Phone photos (HEIC, HEIF, JPEG, PNG, WebP, AVIF, GIF, TIFF and BMP) can be uploaded for still-pose review. DNG RAW photos are supported on macOS. Video uploads also accept 3GP, 3G2 and WebM where the local decoder supports their codecs. Use video for repetition counts, hold duration and movement form scoring.

The form cue agreement score averages the proportion of measured angles within configured alignment targets. A score is shown only when at least one check has sufficient visibility and at least 60% of sampled frames contain a primary joint measurement. It measures the configured cues, and the number of assessed checks is shown alongside it. Many manual variants share movement rules or have only range feedback, and overall form is unverified.

Videos are processed on your computer in a temporary directory, removed after each analysis. The app binds only to localhost. Press Ctrl-C in the terminal to stop it. Use `--port 8766` if the default port is occupied.

## Advanced features

- **3D pose:** on macOS 14 and later, Apple Vision estimates 3D joints from each sampled frame. The report uses 3D joint angles when at least 60% of frames have 3D results; otherwise it uses the original 2D measurements. The pose preview can be rotated. A single-camera 3D estimate remains imperfect, especially under occlusion. [Apple Vision documentation](https://developer.apple.com/documentation/vision/identifying-3d-human-body-poses-in-images).
- **Fastest sampling:** choose 3 frames per second with 2D-only measurements to skip Apple Vision's separate 3D inference. Windows and Linux use a single MediaPipe model and therefore save inference time primarily through the lower sampling rate.
- **Hardware acceleration:** Apple Vision selects a supported Neural Engine or Metal GPU for its main compute stage, with automatic device selection as a fallback. Windows and Linux attempt the MediaPipe GPU delegate and retry with the CPU on failure. The pinned Windows package may not support GPU inference, including on integrated GPUs. The report displays the inference backend used. OpenCV attempts hardware-assisted video decoding where available.
- **Learned recognition:** confirm or manually select an exercise, then click **Learn from confirmed exercise**. The app stores derived pose features locally in `.gym-training.json`, with no video files. It uses a nearest-neighbor classifier when at least two distinct examples of a label are available and the match is sufficiently close. Learned matches still require confirmation before form scoring. Different views, body types, and exercise variations need separate training examples; no real-video training set is bundled.
- **Live camera:** click **Start live camera** and allow browser camera access. The app samples camera images periodically and updates the report and skeleton. It is intended for slow movements and holds; actual sampling speed depends on the computer and is not full-frame-rate video. Stop the camera to review, confirm, or save the set.
- **Repetition breakdown:** completed repetitions include start and end times, range, and available form cues. Click Review to seek to a repetition in a recorded video. Hip-height fallback repetitions include timing without a knee-angle score.
- **Workout log:** save a confirmed set with weight and notes, use the rest timer, and view exercise-specific progress and volume. The workout log is stored in the local SQLite database and can be exported as JSON.

To train from a collection of labeled clips, create exercise-name folders (for example `dataset/squat/clip1.mov` and `dataset/curl/clip1.mov`) and run:

```sh
python3 classifier.py dataset
```

The training command ingests each clip through the selected local pose backend. Add multiple independent recordings per exercise, and validate on held-out clips. The model learns pose feature similarity, rather than recognizing equipment or providing a general video understanding model.

## Run

Install Apple's command-line developer tools (`xcode-select --install`), then run:

```sh
python3 gym.py /path/to/squat-video.mov
```

Open `skeleton.svg` to see the detected pose at the deepest observed knee bend. Use `--fps 3` to analyze fewer frames or `--preview /path/to/pose.svg` to change the preview path. The macOS program caches its compiled Swift bridge in `.gym-cache/` and collects sampled frames for recognition. On Windows, use the same CLI after installing the portable backend.

## Recording tips and limits

Film one person from the side, with the entire body visible. Keep the camera still and use good lighting. Start and finish each squat standing; the counter requires a visible standing–bending–standing cycle. The 110° depth cue and 155° standing threshold are rough 2D heuristics, not universal form standards. The preview is a schematic, not an overlay on the original video. Different camera angles, occlusion, body proportions, and fast movements can make estimates wrong. The program estimates exercise identity but cannot verify safe form; do not use it to diagnose injury or replace a qualified coach. Exercise selection and all cues require validation.

## Exercise selection

Use `python3 gym.py --help` to list all 150 exercise selections. Example:

```sh
python3 gym.py /path/to/video.mov --exercise pushup
```

`exercises.yaml` contains the joint triplets and angle thresholds in YAML format. These rules are experimental, unvalidated range-of-motion estimates, not definitions of good or bad form. They include experimental body alignment checks. Load, pain, and injury risk cannot be assessed. Lunge counting does not distinguish legs. Arm exercises count an extended–bent–extended cycle, which may not match the start and end of every repetition. Perspective and occlusion can distort measured angles. Both pose backends scale the image axes to preserve image proportions. The program cannot determine whether a movement is safe or performed correctly.

Automatic recognition attempts eight movement categories: squat, lunge, push-up, curl, shoulder press, deadlift, arm raise (labeled lateral raise), and bent-over row. Other catalog entries use manual selection. Equipment, grip, and similar movement variants cannot reliably be distinguished from 2D joints alone. It selects the closest supported movement, even from a partial cycle, and marks weak or competing matches as uncertain. Alternative candidates are shown in the app. Completed cycles with matching pose context outrank lingering poses. Uncertain matches require confirmation before displaying a form score. If no exercise matches but joints are visible, a general pose review shows measured joint ranges and a skeleton preview. Static recognition measures sustained squat, lunge, plank, bridge, curl, push-up and overhead positions. Manual selection includes additional hold variations. Pose rules are configurable in exercises.yaml. Manual squat selection automatically uses squat-hold rules when a steady bent position is detected. The latest extracted pose is cached in memory so changing exercise selection does not require decoding the clip again. Squat recognition can use one visible leg. With frontal footage it can also estimate cycles from hip lowering when projected knee angles are inconclusive. Lunge recognition uses changes in projected ankle spacing relative to the standing stance. Camera direction still affects the measurements. Use manual selection when recognition fails. Film one exercise per clip.

The report lists observable angle cues as good, needing attention, or unclear. The configurable `checks` in exercises.yaml contain joint triplets, minimum or maximum target angles, and coaching text. Checks require at least 60% usable frames and report the count of frames within or outside the target. Numeric thresholds are experimental engineering estimates; ACE guidance linked in the rules informs the qualitative cues. Overall form remains unverified.

## Expanded catalog

The catalog covers 150 exercise selections across lower body, upper body, core, and static holds. Each selection uses an experimental joint-angle range for repetitions or a target angle for holds. Some variants share the same primary movement rules. Hold time is estimated from sampled frames within the target and is not necessarily continuous. Exercise-specific alignment checks are available when defined in the catalog; other entries report range and general coaching cues.

The ACE exercise library is a reference for exercise technique. The numerical targets are local heuristics, not thresholds established by ACE. For validated exercise recognition and technique scoring, labeled recordings across camera views and exercise variants are still required.

Camera views: side and oblique views are best for sagittal joint-angle checks, while frontal footage can support squat recognition through hip-height change. Hip-height repetitions are labeled separately and do not produce a form score, because the projected knee angles can be misleading. A moving or tilted camera can still invalidate these estimates. Record one full movement with a stable, level camera.

MediaPipe backend documentation: [Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker). The repository includes a Windows CI workflow for dependency installation, model setup, and image/video smoke testing. The workflow must run on GitHub to verify Windows execution; actual form accuracy still needs labeled video validation.

## Contributing

Pull requests are warmly welcome! Contributions of any size are appreciated, including bug fixes, new exercises, improved pose recognition, form analysis, documentation, and platform support.
