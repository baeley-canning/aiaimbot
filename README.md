# VisionLab

A Windows desktop workstation for building your own object-detection datasets, training and comparing detection
architectures (RF-DETR, YOLO26), AI-assisted labelling (Grounding DINO, Florence-2), multi-object tracking
(ByteTrack, BoT-SORT, SORT, centroid) and movement-prediction research, with a Python SDK and a local API for
integration with games and tools you build yourself.

VisionLab is **model-independent**: every architecture is a plug-in behind one adapter interface, so the dataset
manager, annotation studio, training centre, detection/tracking studios, benchmark centre and SDK work with any
model you add later (see `docs/MODEL_ADAPTERS.md`).

---

## 1. Requirements

| | Tested on this machine |
|---|---|
| OS | Windows 11 Pro |
| CPU | Intel Core i5-14400 (10 cores / 16 threads) |
| RAM | 32 GB (16 GB works) |
| GPU | NVIDIA GeForce RTX 5060 8 GB (Blackwell, compute 12.0), driver 610.88 |
| Python | 3.12 (3.11 - 3.13 supported) |

RTX 50-series GPUs need a PyTorch build compiled for CUDA 12.8 or newer (sm_120 kernels). The installer installs
PyTorch 2.14.1 built for CUDA 13.0, which works with any driver >= 580. On older drivers use `-Cuda cu128`.
Without an NVIDIA GPU everything still runs on the CPU (slowly for training).

Disk: about 6 GB for the Python environment, plus model weights (YOLO26n 5 MB, RF-DETR Nano 350 MB,
Grounding DINO Tiny 0.7 GB, Florence-2 Base 0.5 GB - each downloaded on first use only).

## 2. Installation (one time)

1. Install Python 3.12 (64-bit) from python.org if it is not installed ("Add python.exe to PATH" is not required).
2. Double-click **`install.bat`** in this folder (or run `powershell -ExecutionPolicy Bypass -File scripts\install.ps1`).

The installer:

* creates the virtual environment in `%LOCALAPPDATA%\VisionLab\venv` - deliberately **outside OneDrive**
  (this folder lives on a OneDrive-synced Desktop; syncing a 6 GB environment would be slow and fragile),
* installs PyTorch with CUDA, then everything in `requirements.txt` with PyTorch pinned,
* removes the CPU-only `onnxruntime` that some packages pull in (it would hide the GPU build),
* prints an environment check (GPU, CUDA, ONNX Runtime providers),
* writes `.vscode/settings.json` so VS Code uses the right interpreter, and creates **VisionLab** shortcuts on the
  desktop and in the Start menu.

Options: `scripts\install.ps1 -Cuda cu128` (older drivers), `-Cuda cpu`, `-VenvPath D:\envs\visionlab`, `-NoShortcut`.

## 3. Launching

* Double-click the **VisionLab** desktop shortcut, search "VisionLab" in the Start menu, or double-click
  **`VisionLab.bat`**.

VisionLab is not a single `.exe`: it is a Python application run by the virtual environment's `pythonw.exe`
(no console window). Bundling PyTorch, CUDA and the model libraries into one executable would produce a
multi-gigabyte package that has to be rebuilt after every change, so the shortcuts point at the environment instead.

Other ways to launch:

* in VS Code: Run and Debug -> "VisionLab (desktop app)", or
* in VS Code: Run and Debug -> "VisionLab (desktop app)", or
* `"%LOCALAPPDATA%\VisionLab\venv\Scripts\python.exe" -m visionlab`

`python -m visionlab --headless-check` prints the detected hardware and backends without opening the UI.

Projects, the model cache and backups are stored in `%USERPROFILE%\VisionLabData` (change it in Settings).
Settings and logs are in `%APPDATA%\VisionLab`.

## 4. Your first hour

1. **Projects -> Create example project.** Generates 240 labelled "arena" images (Target / Friendly / Enemy / Vehicle,
   including negatives) and a 12 s demo video with exact ground-truth trajectories.
2. **Training Centre** -> Architecture "RF-DETR", size "Nano" -> **Recommend settings for this GPU** -> Start training.
   Watch loss, precision, recall, mAP50, mAP50-95, GPU load, VRAM, speed and ETA live. Try Pause, then Resume, then
   "Stop safely". Train a YOLO26 Nano run too.
3. **Benchmark Centre** -> tick both trained models -> Run benchmark. Both are evaluated on the same test images with
   the same metric code; compare accuracy, FPS, latency, VRAM and file size at several resolutions.
4. **Detection Studio** -> Source "Video file" -> the project's `media\arena_demo.mp4` -> Run. Compare two models side
   by side, adjust confidence live, record an annotated video.
5. **Tracking Studio** -> same video -> tracker ByteTrack, prediction overlay "IMM" -> Run, then **Compare trackers...**
   (exact MOTA / IDF1 / ID switches because the demo video has ground truth). **Save trajectories to project**.
6. **Prediction Laboratory** -> the ground-truth and tracked trajectories are listed -> Evaluate predictors. "Skill"
   shows how much better than "assume it stops" each model is, per horizon; the coverage plot shows whether its
   uncertainty is honest. The Trajectory explorer shows position, velocity, acceleration, forecast and error over time.

### Working with your own data

1. **Projects -> New project** (edit the default classes, e.g. Target, Friendly, Enemy, Vehicle...).
2. **Dataset Manager -> Import** images, folders, ordered image sequences or videos (frame extraction with
   FPS/step, time range, near-identical-frame skipping). Exact duplicates are skipped automatically; *Tools* finds
   near-duplicates, splits train/val/test (stratified), downscales large images and validates boxes.
3. **Annotation Studio** - draw boxes (W), select/move/resize (E), classes 1-9, delete (Del), undo/redo (Ctrl+Z/Y),
   next unlabeled (U), mark an image as a *negative* example with no objects (N). Every change saves immediately.
4. **AI assist** (Annotation Studio): pick Grounding DINO or Florence-2, write prompts such as
   "human characters wearing armour" and map each to a class. Suggestions are stored as **unverified** (dashed,
   "?"), the image moves to *review*, and it is excluded from training until you approve (V), edit or reject (X)
   every suggestion. Use "Review (R)" to step through them.
5. Train, benchmark, then use the best model in the Detection/Tracking studios or from your own code (section 6).

## 5. Models and licences (verified for the installed versions)

| Architecture | Package | Variants in VisionLab | Training | Licence |
|---|---|---|---|---|
| RF-DETR | `rfdetr` 1.12.1 | Nano (384 px), Small (512), Medium (576) | yes (PyTorch Lightning) | Apache-2.0 |
| YOLO26 | `ultralytics` 8.4.218 | n, s, m (640 px) | yes | **AGPL-3.0** - models you train are AGPL unless you buy an Ultralytics licence |
| Grounding DINO | `transformers` 5.24.1 | Tiny, Base | no (zero-shot; no supported fine-tuning recipe) | Apache-2.0 |
| Florence-2 | `transformers` 5.24.1 (native class) | Base, Large | no (zero-shot) - outputs **no confidence scores** | MIT |
| ONNX Runtime | `onnxruntime-gpu` 1.32 | any exported model | - | MIT (model keeps its own licence) |

If you intend to ship a game commercially with a trained detector, RF-DETR (Apache-2.0) avoids AGPL obligations.

## 6. Using VisionLab from your own code / game

* **Python SDK** - `from visionlab.integrations.sdk import Perception`; `Perception.from_weights(path, tracker="bytetrack",
  predictor="kalman_cv").process(frame)` returns detections, track ids, positions, velocities and predictions.
* **Local API** (Integrations page or `python -m visionlab.integrations.api_server --weights best.pt`): HTTP + WebSocket
  on `127.0.0.1:8765` (`/detect`, `/track`, `/ws`, interactive docs at `/docs`).
* **Ground-truth feed**: your game sends exact object positions as UDP JSON; VisionLab records them as trajectories,
  separate from the vision pipeline.

See `docs/SDK_AND_API.md` and `docs/GAME_INTEGRATION.md` (Unity / Unreal / Godot snippets).

For Windows camera tracking in your own offline game, open Tracking Studio, select Screen capture and the
game monitor, choose a detector, and press Run. Click **Select game window** and bring your game to the front
within three seconds. The selection survives Stop and Run. Use **Clear** to disconnect it. Hold the selected
mouse button or key to follow an observed target. **Aim response** adjusts camera speed, and **Marker smoothing**
adjusts the display marker. The mouse status shows whether VisionLab is waiting for focus, a hold key, or a track.
Screen recordings from Tracking Studio also save this status to a matching `.mouse.csv` file. Its timestamps
use the video's clock. Mouse status includes whether Windows accepted or rejected a movement request.
Use **Test aim** to replay a two-player crossing with a simulated camera and check the current response
and camera scale. Real-game camera sensitivity depends on the active zoom and input settings.
Use a borderless game centered on the captured monitor. The game must accept Windows relative mouse input.

## 7. Tests

```
scripts\run_tests.bat          # 60 fast tests: storage, formats, trackers, predictors, metrics, API, UI
scripts\run_tests.bat --gpu    # + end-to-end: real training subprocess, perception pipeline, benchmark
```

## 8. Project layout

```
visionlab/
  core/          settings, paths, logging, SQLite project store, project import/export
  datasets/      imports (images/folders/sequences/video), YOLO/COCO conversion, splits, statistics, validation
  annotation/    AI-assisted pre-labelling service
  models/        adapter interface, registry/plugins, model manager, adapters/ (YOLO26, RF-DETR, Grounding DINO, Florence-2, ONNX)
  training/      VRAM-aware recommendations, run preparation, subprocess worker + protocol
  inference/     frame sources (image, folder, video, webcam, screen), rendering, perception pipeline
  tracking/      Kalman filter, ByteTrack, BoT-SORT, SORT, centroid, metrics (CLEAR-MOT/IDF1), comparison
  prediction/    9 predictors (Kalman, IMM, LS, Holt, learned...), synthetic trajectories, evaluation
  benchmarking/  architecture-independent evaluator, benchmark runner + worker
  integrations/  SDK, local API (FastAPI), client, game ground-truth receiver
  hardware/      GPU detection, NVML monitoring, performance profiles, diagnostics
  examples/      procedural example project + demo video with ground truth
  ui/            PySide6 application (13 pages), annotation canvas, background workers
configs/         performance_profiles.yaml
plugins/         drop-in model adapters (see _example_adapter.py)
docs/            architecture, adapters, SDK/API, game integration, performance measurements
tests/           pytest suite
```

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| "PyTorch has no CUDA kernels for this GPU" | Re-run the installer (RTX 50-series needs CUDA >= 12.8 builds). |
| Training fails with "out of memory" | Use *Recommend settings* (it reads free VRAM right now), halve the batch, close games/browsers. |
| Data-loader worker crash on Windows | Lower *Data workers* to 0-2, disable RAM caching. |
| ONNX model runs on CPU | Hardware page -> *Test ONNX Runtime CUDA* shows the provider actually used. Re-run the installer to restore `onnxruntime-gpu`. |
| TensorRT export unavailable | TensorRT is optional (`pip install tensorrt-cu13`, several GB). ONNX Runtime CUDA and PyTorch FP16 still use the GPU. |
| Logs | Settings -> *Open logs folder*; each training run also has `worker.log` and `events.jsonl` in its run folder. |

Development progress, verified results and known limitations: `DEVELOPMENT_STATUS.md`.
