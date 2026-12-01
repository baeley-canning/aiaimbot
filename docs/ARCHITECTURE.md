# VisionLab architecture

## Layers

```
            ui/ (PySide6 pages, annotation canvas, media worker, background-task helpers)
                 |                       |                               |
   training/ benchmarking/ (subprocess workers)    inference/ (pipeline)   integrations/ (SDK, API, ground truth)
                 |                       |                 |                 |
           models/ (adapter interface + registry + manager)      tracking/      prediction/
                 |                                                   (pure numpy/OpenCV, detector-independent)
           datasets/  annotation/
                 |
           core/ (settings, paths, logging, SQLite project store)      hardware/ (GPU, NVML, profiles)
```

Lower layers never import higher ones; nothing below `ui/` imports Qt. Detection, tracking, prediction and
visualisation are separate modules that only meet in `inference/pipeline.py`.

## Data model (one SQLite file per project)

| Table | Purpose |
|---|---|
| `classes` | name, colour, order (order = training class index) |
| `images` | content-hashed file, size, split, **status** (`unlabeled` / `labeled` / `negative` / `review`), dHash |
| `annotations` | absolute-pixel `x, y, w, h`, class, `source` (`manual`, `ai:<model>`, `import:*`), confidence, **verified** |
| `training_runs` | config, per-epoch history, best metrics, run folder, checkpoints, error explanation |
| `models` | registered weights (trained, imported, exported) with class names and metrics |
| `benchmarks`, `exports`, `history`, `trajectories`, `meta` | results, provenance, audit log, prediction data |

Status is recomputed on every annotation change: any unverified box -> `review` (excluded from training);
verified boxes -> `labeled`; no boxes -> `unlabeled` unless explicitly confirmed `negative`.
Paths are stored relative to the project root so a project folder can be moved or zipped (`.vlproj`).

Training exports are materialised per run (`runs/<run>/dataset`, hard links) in one layout that both Ultralytics
and RF-DETR read natively: `train|valid|test/{images,labels}` + `data.yaml`.

## Process and thread model

| Work | Where | Why |
|---|---|---|
| Training | `python -m visionlab.training.worker job.json` subprocess | crash isolation, all VRAM returned on exit, UI never blocks |
| Benchmark (per model) | `python -m visionlab.benchmarking.worker job.json` subprocess | clean memory measurements, identical conditions |
| Detection / tracking playback | `MediaWorker` on a `QThread` | low latency, live parameter updates |
| Imports, exports, AI assist, model loading | `run_task` (`QThread` + UI-thread relay object) | progress + cancel |
| GPU monitoring | NVML on a 1 s UI timer | system-wide VRAM including other apps |

Workers stream JSON lines prefixed `@@VL@@` (`training/protocol.py`) - `status`, `batch`, `epoch`, `checkpoint`,
`result`, `error` - and also append them to `events.jsonl` in the run folder, which is the source of truth when
the run is finalised. Pause/stop use flag files in `runs/<run>/control/` checked from framework callbacks:
pause blocks the training loop (GPU state kept), stop finishes the batch, validates and checkpoints.
Workers run with their run folder as working directory so framework defaults never write into the repository.

Qt rule enforced in `ui/workers.py`: worker signals connect to slots of a QObject living in the UI thread, never to
bare functions (which Qt would run in the worker thread).

## Model lifecycle

`models/manager.py` keeps at most one model resident (unless "allow several models" is enabled), retries a load
after freeing everything on CUDA OOM, and finally falls back to the CPU instead of crashing. `unload()` releases
framework objects and calls `torch.cuda.empty_cache()`.

## Tracking

All trackers share `Track` / `TrackerConfig` / `BaseTracker` and a size-scaled constant-velocity Kalman filter in
(cx, cy, w, h). Two VisionLab-specific choices, both measured on the example video (see `docs/PERFORMANCE.md`):

* **soft class penalty** instead of a hard class gate (detectors flicker between similar classes);
* **motion-gated re-acquisition** of lost tracks by centre distance with a radius that grows while lost
  (IoU cannot re-attach small, fast objects after a gap). Set `reacquire_radius=0` for textbook ByteTrack/BoT-SORT.

## Prediction

Predictors consume `(t, x, y)` observations and return a mean plus 2x2 covariance for any horizon. The evaluator
measures error, skill against the last-position baseline and calibration (share of truths inside the predicted
68 % / 95 % regions), with trajectory-level train/test splits for learned predictors.
