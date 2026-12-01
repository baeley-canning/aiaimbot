# Performance measurements (RTX 5060 8 GB, i5-14400, Windows 11)

All numbers were measured with VisionLab itself on 2026-11-25 (driver 610.88, PyTorch 2.14.1+cu130,
Ultralytics 8.4.218, rfdetr 1.12.1, ONNX Runtime 1.32). About 1.8 GB of VRAM was already used by other
applications. They describe *this* machine and the synthetic example data - re-measure on your own data in the
Benchmark Centre before drawing conclusions.

## GPU stack

| Test | Result |
|---|---|
| Matmul 4096x4096 | FP32 11.5 TFLOPS, FP16 39.2 TFLOPS, BF16 39.5 TFLOPS |
| PyTorch kernels | sm_120 present (CUDA 13.0 runtime, cuDNN 9.24) |
| ONNX Runtime | CUDA execution provider verified active (diagnostic conv net 0.71 ms/run) |
| TensorRT | not installed (optional) |

## Training memory (used to calibrate "Recommend settings")

| Model | Batch @ size | Peak extra VRAM |
|---|---|---|
| YOLO26n | 16 @ 640 | 2.83 GB |
| YOLO26s | 16 @ 640 | 5.02 GB |
| RF-DETR Nano | 4 @ 384 | 3.22 GB |
| RF-DETR Nano | 8 @ 384 | 5.44 GB |

RF-DETR needs ~4x more memory per image than YOLO26n; VisionLab therefore keeps RF-DETR batches small and uses
gradient accumulation for an effective batch of 16.

Training speed on the 240-image example (191 train images, AMP): YOLO26n ~5 s/epoch at batch 16; RF-DETR Nano
~6 s/epoch at batch 8 (first epoch slower: data loader and cuDNN warm-up).

## Accuracy vs speed on the example test split (VisionLab evaluator, identical conditions)

| Model (short training) | Input | mAP50-95 | mAP50 | FPS | Latency mean | Peak VRAM | File |
|---|---|---|---|---|---|---|---|
| RF-DETR Nano, 2 epochs | 384 | 0.935 | 1.000 | 80 | 12.6 ms | 377 MB | 115 MB |
| RF-DETR Nano, 2 epochs | 480 | 0.943 | 0.992 | 69 | 14.5 ms | 377 MB | 115 MB |
| YOLO26n, 3 epochs | 640 | 0.540 | 0.937 | 81 | 12.3 ms | 197 MB | 5.2 MB |
| YOLO26n, 3 epochs | 480 | 0.559 | 0.926 | 84 | 12.0 ms | 197 MB | 5.2 MB |
| YOLO26n COCO-pretrained (no custom classes) | 640 | 0.000 | 0.000 | 60 | 16.6 ms | 197 MB | 5.3 MB |

With very little training, RF-DETR's DINOv2 backbone localises far more precisely (mAP50-95) on this data; YOLO26
is much smaller on disk and memory. Longer YOLO26 training narrows the gap - compare on your own data.

Latency includes pre/post-processing in Python (what an application sees). The pretrained model scores 0 because
none of its COCO classes are named like the project's classes - the evaluator matches by class name, by design.

## Inference backends (YOLO26n, 640, same image)

| Backend | Latency | Notes |
|---|---|---|
| PyTorch CUDA FP16 (Ultralytics) | 12.4 ms | default |
| ONNX Runtime CUDA EP, FP16 graph, NMS embedded | 23.1 ms | outputs match PyTorch; slower here because pre-processing is numpy and the model is tiny |

Exporting with the NMS-free one-to-one head is possible (`embed_nms=False`), but after short trainings that head
disagreed with the default head, so VisionLab exports the same head that PyTorch inference uses.

## Detection / tracking playback (UI, 960x540 demo video)

| Mode | Processing FPS |
|---|---|
| Detection, RF-DETR Nano + YOLO26n side by side, recording | 23 |
| Tracking (ByteTrack) + IMM prediction overlay, recording | 36 |

## Tracking on the demo video (360 frames, 6 objects, ground truth)

Perfect detections from ground truth (isolates tracker behaviour):

| Tracker | MOTA | IDF1 | ID switches |
|---|---|---|---|
| ByteTrack, hard class gate, 10 % label flips | 0.863 | 0.766 | 111 |
| ByteTrack, soft class penalty, 10 % label flips | 0.987 | 0.826 | 9 |
| ByteTrack + re-acquisition, 10 % label flips | 0.992 | 0.909 | 3 |

Real RF-DETR Nano detections (2-epoch model):

| Tracker | MOTA | IDF1 | ID switches | Tracks created |
|---|---|---|---|---|
| ByteTrack (textbook, re-acquire 0) | 0.722 | 0.447 | 21 | 29 |
| ByteTrack + re-acquire radius 1.0 (default) | 0.729 | 0.683 | 6 | 12 |
| ByteTrack + re-acquire radius 1.5 | 0.728 | 0.701 | 4 | 12 |
| Centroid baseline | 0.704 | 0.618 | 5 | 13 |

Tracker cost per frame: centroid 0.07-0.2 ms, SORT 0.08-0.35 ms, ByteTrack 0.26-0.55 ms, BoT-SORT 3.3-3.8 ms
(camera-motion compensation + appearance features). Detection dominates (13-21 ms).

## AI-assisted annotation (4 example images, 12 objects)

| Model | Load (first use incl. download) | Time | Suggestions | IoU >= 0.5 with a real object |
|---|---|---|---|---|
| Grounding DINO Tiny | 63 s | 1.4 s | 16 | 12 |
| Florence-2 Base | 44 s | 2.6 s | 12 (+4 duplicates removed) | 8 |

Neither model found the concentric-ring "Target" sprites from the prompt "red and white target" - prompts need
tuning per object type, and all suggestions require review.

## Performance profiles

`configs/performance_profiles.yaml` controls the VRAM budget fraction, resolution scale, preferred model size,
inference precision, workers and epochs used by "Recommend settings". With 6.3 GB free, "Balanced" recommends
YOLO26n batch 24 @ 640 (~3.9 GB) and RF-DETR Nano batch 8 @ 384 with 2-step gradient accumulation.
