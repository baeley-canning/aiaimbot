# VisionLab - development status

Last updated: 2026-11-25 (stage 1 complete). Status meanings: **Verified** = exercised end-to-end on the target
machine (RTX 5060 8 GB) and/or covered by automated tests; **Implemented** = code complete and reviewed but not
exercised against real hardware/data in this session; **Not implemented** = deliberately out of scope so far.

## Environment findings

* GPU is an **RTX 5060 8 GB** (the spec mentioned an RTX 5050 - same Blackwell generation and VRAM); RAM is 32 GB.
* Blackwell (sm_120) needs CUDA >= 12.8 PyTorch builds: installed PyTorch 2.14.1+cu130, verified kernels run.
* The repository is in a **OneDrive-synced** folder, so the virtual environment lives in
  `%LOCALAPPDATA%\VisionLab\venv` and data in `%USERPROFILE%\VisionLabData`.
* `rfdetr[onnx]` pulls CPU `onnxruntime`, which shadows `onnxruntime-gpu`; requirements and installer handle it.

## Feature status

| Area | Status | Evidence |
|---|---|---|
| Hardware detection, NVML monitoring, CUDA/ORT/TensorRT reporting, compute benchmark | Verified | Hardware page; FP16 39 TFLOPS; ORT CUDA EP proven active |
| Performance profiles + VRAM-aware recommendations | Verified | memory model calibrated from measured runs; UI recommendation used for a real run |
| Projects (SQLite per project, create/open/export/import/backup/delete, history) | Verified | unit tests (round-trip export/import) + UI |
| Dataset import: images, folders, sequences, video frame extraction, YOLO, COCO | Verified | unit tests (incl. video), example project |
| Dedup (exact + perceptual), splitting (stratified), statistics, validation, resizing | Verified | unit tests, UI screenshots |
| YOLO / COCO export (model-independent internal format) | Verified | round-trip tests; used by every training run |
| Annotation Studio (draw/move/resize, zoom/pan, undo/redo, shortcuts, class visibility, autosave, negatives, status indicator, per-image validation) | Verified | UI tests incl. undo/redo across delete/re-create; screenshots |
| AI-assisted annotation (Grounding DINO Tiny, Florence-2 Base), review workflow, quality filters | Verified | real GPU run: 16/12 suggestions, images forced to `review` |
| Model adapter system + plugin discovery | Verified | plugin test; example plugin loads and detects |
| RF-DETR (Nano/Small/Medium) inference + training | Verified (Nano) | trained, benchmarked, ONNX-exported; Small/Medium not trained in this session |
| YOLO26 (n/s/m) inference + training | Verified (n, s) | trained n and s; m not trained in this session |
| Grounding DINO / Florence-2 inference | Verified | open-vocabulary detection on GPU (FP16) |
| Training: live metrics, ETA, GPU charts, pause/resume, safe stop, resume from checkpoint, runs never overwritten, failure explanations | Verified | scripted pause -> resume -> stop mid-epoch -> resume to completion for **both** architectures; UI run |
| ONNX export + ONNX Runtime CUDA inference (YOLO26, RF-DETR) | Verified | outputs match PyTorch |
| TensorRT export | Implemented, untested | requires the optional `tensorrt` package (not installed) |
| Detection Studio (image/folder/video/screen, compare 2 models, live confidence/class/prompt/size, history, save frame, record video) | Verified | UI run on demo video with side-by-side models and recording |
| Webcam source | Implemented, untested | no webcam attached; graceful error verified |
| Tracking engine: Kalman, ByteTrack, BoT-SORT (GMC + appearance), SORT, centroid; velocities, histories, trajectories, expiry, occlusion handling | Verified | unit tests + ground-truth evaluation |
| Tracking metrics (durations, lost/reacquired, est. ID switches, stability) and CLEAR-MOT/IDF1 vs ground truth; tracker comparison | Verified | demo video results in docs/PERFORMANCE.md |
| Prediction Lab: 9 predictors with uncertainty, synthetic trajectories, CSV import, evaluation (error, skill, calibration, NLL), explorer | Verified | unit tests + UI run |
| Benchmark Centre (same material/conditions, fresh process per model, accuracy/FPS/latency/VRAM/size, resolutions, charts, CSV) | Verified | UI and scripted runs |
| Python SDK, local API (HTTP + WebSocket), client | Verified | API tests with a fake detector; SDK on real GPU (end-to-end test) |
| Game ground-truth feed (UDP) | Verified | round-trip test, UI test sender |
| Installer, launcher, VS Code config, docs | Verified on this machine (environment created by the same steps); installer not re-run from scratch |

## Issues found and fixed during verification

* Background-task callbacks ran in worker threads (Qt crash) -> UI-thread relay object.
* Ultralytics fires a duplicate epoch callback for the final validation -> detected and suppressed.
* Ultralytics silently starts a *new* 100-epoch training when asked to resume a finished checkpoint, writing into
  `./runs` -> resumable `resume.pt` per epoch, refusal with explanation, workers run inside their run folder.
* Hard class gating broke tracks on detector label flicker (111 ID switches) -> soft class penalty (9).
* IoU association could not re-acquire small, fast objects after gaps -> motion-gated re-acquisition
  (IDF1 0.447 -> 0.683 on real detections). Textbook behaviour remains available (`reacquire_radius = 0`).
* ONNX export used a different YOLO26 head than PyTorch inference -> export with embedded NMS (same head).

## Known limitations

* Grounding DINO and Florence-2 are zero-shot only (no supported fine-tuning recipe in their official packages).
  Florence-2 produces no confidence scores.
* YOLO26 is AGPL-3.0: trained models inherit it unless you obtain an Ultralytics licence. RF-DETR Nano/Small/Medium
  are Apache-2.0.
* Re-identification uses colour-histogram appearance features, not a deep ReID network.
* "Pause" keeps GPU memory allocated (instant resume). To free VRAM use "Stop safely" and resume later.
* Undo/redo history is per image (it resets when you switch images; edits themselves are always saved).
* ONNX Runtime inference is slower than PyTorch FP16 for nano models in this implementation (numpy pre-processing).
* INT8 quantisation is not exposed in the UI.
* Only single-GPU training (Windows does not support Ultralytics multi-GPU DDP).

## Next stages (proposed)

1. Train RF-DETR Small / YOLO26s on a real game dataset; refine memory constants for Small/Medium/m variants.
2. Optional TensorRT installation path and engine benchmarking; GPU pre-processing for ONNX Runtime.
3. Learned sequence predictors (GRU/transformer) in the Prediction Lab, trained on recorded game trajectories.
4. Deep ReID embeddings for BoT-SORT; tracker hyper-parameter search against ground truth.
5. Active learning: prioritise images for annotation by model uncertainty; semi-automatic labelling with trained models.
