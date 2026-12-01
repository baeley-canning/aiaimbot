# Adding a detection architecture

Every model in VisionLab is a `DetectorAdapter` (`visionlab/models/base.py`). Implement one class and every part
of the application can use the new architecture: Model Library, Detection/Tracking studios, Benchmark Centre,
AI-assisted annotation, SDK and local API - and, if you implement `train`, the Training Centre.

## Quick start

1. Copy `plugins/_example_adapter.py` to `plugins/my_model.py` (files starting with `_` are ignored).
2. Change `info.key`, implement `load` and `_predict`.
3. Restart VisionLab. Plugins are also loaded from `<data folder>/plugins`. Import errors are shown in the Model
   Library details panel instead of crashing the app.

## Contract

| Member | Required | Notes |
|---|---|---|
| `info: ModelInfo` | yes | key, name, variants (`VariantInfo`: native size, pretrained weights id, training-memory constants), capabilities, licence, `requires` (import names), `training_note` |
| `load(weights, variant, device, precision, **kw)` | yes | `weights=None` means official pretrained weights for `variant`. `kw` may contain `class_names`, `imgsz`. Set `self._class_names`, `self._loaded = True` |
| `_predict(image_bgr, conf, iou, imgsz, prompt) -> Detections` | yes | image is uint8 BGR HxWx3; return absolute-pixel xyxy, confidence, class ids and **labels** (labels are used to match ground truth and project classes by name) |
| `predict_batch` | optional | default loops over `predict` |
| `backend()` | recommended | describe the execution backend *actually* used (shown in the UI and benchmarks) |
| `_release()` | recommended | drop framework objects; `unload()` then empties the CUDA cache |
| `train(request, reporter, control) -> TrainOutcome` | optional | add `Capability.TRAIN`; see below |
| `export(weights, fmt, out_dir, imgsz, half)` | optional | add `Capability.EXPORT_ONNX` / `EXPORT_TENSORRT` |
| `read_class_names(weights)` | optional | lets "Import weights" fill class names automatically |

Register with the `@register` decorator from `visionlab.models.registry`.

## Training contract

`TrainRequest` gives you absolute paths to the run folder and a dataset in YOLO layout
(`data.yaml`, `train|valid|test/{images,labels}`), the class list and all hyper-parameters chosen in the UI
(`epochs, imgsz, batch, lr (None = framework default), optimizer, weight_decay, augmentation dict, patience
(0 = off), checkpoint_period, device, amp, workers, seed, pretrained, resume_from, grad_accum_steps`).

While training:

* call `reporter.batch(epoch, epochs, batch, batches, loss)` every few batches (drives progress, speed and ETA);
* call `reporter.epoch(epoch, epochs, metrics)` after validation using the standard keys
  `train_loss, val_loss, precision, recall, map50, map50_95, lr` (extra keys are kept and logged);
* call `reporter.checkpoint(path, "last")` with a **resumable** checkpoint;
* honour `control.pause_requested` (call `control.wait_while_paused()`) and `control.stop_requested`
  (finish the step, save, return `TrainOutcome(status="stopped", ...)`).

Return `TrainOutcome(status, best_weights, last_checkpoint, final_metrics, message)`. Raise on failure - the worker
converts exceptions into an explanation shown in the Training Centre (`training/worker.py::explain_failure`).

Set `VariantInfo.train_mem_base_mb` / `train_mem_per_image_mb` from a measured run (peak VRAM at two batch sizes)
so "Recommend settings" sizes batches correctly for the new architecture.

## Existing adapters as references

* `adapters/ultralytics_yolo.py` - callbacks into the Ultralytics trainer, safe stop via `trainer.stop`,
  resumable checkpoint copy, ONNX/TensorRT export.
* `adapters/rfdetr_adapter.py` - injects a PyTorch Lightning callback through `rfdetr.training.build_trainer`.
* `adapters/grounding_dino.py`, `adapters/florence2.py` - open-vocabulary (`Capability.OPEN_VOCAB`) using `prompt`.
* `adapters/onnx_runtime.py` - a pure runtime backend with explicit pre/post-processing.

## Trackers and predictors

Trackers and predictors are pluggable the same way: subclass `tracking.base.BaseTracker` and call
`tracking.registry.register_tracker(key, cls)`, or subclass `prediction.base.Predictor` and add it to
`prediction.predictors.PREDICTORS`.
