"""Generic ONNX Runtime detector for models exported from VisionLab.

Supported output layouts (auto-detected):
* ``(1, N, 6)`` ``[x1, y1, x2, y2, score, class]`` - YOLO26 exported with the NMS-free head (``nms=False``)
* ``(1, 4 + C, N)``                                   - raw Ultralytics head (NMS applied here)
* ``dets (1, Q, 4)`` + ``labels (1, Q, C)``           - RF-DETR (normalised cxcywh + class logits)

The execution provider ONNX Runtime *actually* selected is reported by :meth:`backend`, so a silent fallback
from CUDA to CPU is always visible.
"""
from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visionlab.models.base import Capability, DetectorAdapter, Detections, ModelInfo, VariantInfo
from visionlab.models.registry import register

log = logging.getLogger(__name__)
_dlls_preloaded = False


def letterbox(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    th, tw = size
    r = min(th / h, tw / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    top, left = (th - nh) / 2, (tw - nw) / 2
    out = cv2.copyMakeBorder(resized, int(round(top - 0.1)), int(round(th - nh - top + 0.1)),
                             int(round(left - 0.1)), int(round(tw - nw - left + 0.1)),
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top)


@register
class ONNXRuntimeAdapter(DetectorAdapter):
    info = ModelInfo(
        key="onnx",
        name="ONNX Runtime (exported models)",
        family="Runtime backend",
        description="Runs models exported to ONNX from VisionLab with the CUDA (or CPU) execution provider.",
        variants=(VariantInfo("file", "Exported .onnx file", 640),),
        capabilities=frozenset({Capability.DETECT, Capability.FP16}),
        license="Inherits the licence of the exported model",
        homepage="https://onnxruntime.ai/",
        requires=("onnxruntime",),
        default_variant="file",
        weight_suffixes=(".onnx",),
    )

    def __init__(self) -> None:
        super().__init__()
        self.session: Any = None
        self.layout = "e2e"
        self.active_provider = "?"

    def load(self, weights: str | None = None, variant: str | None = None, device: str = "cuda:0",
             precision: str = "fp16", **kwargs: Any) -> None:
        global _dlls_preloaded
        import onnxruntime as ort

        if not weights:
            raise ValueError("The ONNX adapter needs a .onnx file")
        if device.startswith("cuda") and not _dlls_preloaded and hasattr(ort, "preload_dlls"):
            try:
                import torch  # noqa: F401 - makes torch's bundled CUDA/cuDNN DLLs loadable

                ort.preload_dlls()
            except Exception as exc:
                log.debug("ort.preload_dlls failed: %s", exc)
            _dlls_preloaded = True
        providers: list[Any] = ["CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            idx = int(device.split(":")[1]) if ":" in device else 0
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": idx}))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(weights), so, providers=providers)
        self.active_provider = self.session.get_providers()[0]
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        shape = inp.shape
        self.in_h = int(shape[2]) if isinstance(shape[2], int) else int(kwargs.get("imgsz") or 640)
        self.in_w = int(shape[3]) if isinstance(shape[3], int) else int(kwargs.get("imgsz") or 640)
        outs = self.session.get_outputs()
        names = [o.name for o in outs]
        if "dets" in names and "labels" in names:
            self.layout = "rfdetr"
        else:
            oshape = outs[0].shape
            self.layout = "e2e" if len(oshape) == 3 and oshape[-1] == 6 else "raw"
        self._class_names = list(kwargs.get("class_names") or self._names_from_metadata(weights) or [])
        self.weights, self.variant, self.device = weights, "file", device
        self.precision = "fp16" if self.input_dtype == np.float16 else "fp32"
        self.imgsz = self.in_h
        self._loaded = True
        if device.startswith("cuda") and self.active_provider != "CUDAExecutionProvider":
            log.warning("ONNX Runtime fell back to %s (CUDA provider could not initialise)", self.active_provider)

    def _names_from_metadata(self, weights: str) -> list[str] | None:
        meta = self.session.get_modelmeta().custom_metadata_map
        raw = meta.get("names") or meta.get("class_names")
        if raw:
            try:
                val = ast.literal_eval(raw)
            except Exception:
                try:
                    val = json.loads(raw)
                except Exception:
                    val = None
            if isinstance(val, dict):
                return [str(val[k]) for k in sorted(val)]
            if isinstance(val, list):
                return [str(x) for x in val]
        sidecar = Path(weights).with_suffix(".classes.json")
        if sidecar.exists():
            return list(json.loads(sidecar.read_text(encoding="utf-8")))
        return None

    def _predict(self, image: np.ndarray, conf: float, iou: float, imgsz: int | None, prompt: str | None) -> Detections:
        h0, w0 = image.shape[:2]
        if self.layout == "rfdetr":
            x = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (self.in_w, self.in_h)).astype(np.float32) / 255.0
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            blob = x.transpose(2, 0, 1)[None].astype(self.input_dtype)
            dets, logits = self.session.run(["dets", "labels"], {self.input_name: blob})
            prob = 1 / (1 + np.exp(-logits[0].astype(np.float32)))
            flat = prob.reshape(-1)
            k = min(300, flat.size)
            top = np.argpartition(-flat, k - 1)[:k]
            top = top[flat[top] >= conf]
            q, c = np.divmod(top, prob.shape[1])
            b = dets[0][q].astype(np.float32)
            xyxy = np.stack([(b[:, 0] - b[:, 2] / 2) * w0, (b[:, 1] - b[:, 3] / 2) * h0,
                             (b[:, 0] + b[:, 2] / 2) * w0, (b[:, 1] + b[:, 3] / 2) * h0], axis=1)
            return Detections.from_arrays(xyxy, flat[top], c, self._class_names)
        img, r, (left, top) = letterbox(image, (self.in_h, self.in_w))
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(self.input_dtype) / 255.0
        out = self.session.run(None, {self.input_name: blob.astype(self.input_dtype)})[0][0].astype(np.float32)
        if self.layout == "e2e":
            out = out[out[:, 4] >= conf]
            boxes, scores, cls = out[:, :4], out[:, 4], out[:, 5]
        else:
            pred = out.T  # (N, 4 + C), cxcywh
            cls_scores = pred[:, 4:]
            cls = cls_scores.argmax(1)
            scores = cls_scores[np.arange(len(cls)), cls]
            keep = scores >= conf
            pred, cls, scores = pred[keep], cls[keep], scores[keep]
            boxes = np.stack([pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2,
                              pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2], axis=1)
            if len(boxes):
                xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
                sel = np.array(cv2.dnn.NMSBoxesBatched(xywh, scores.tolist(), cls.astype(int).tolist(), conf, iou)).reshape(-1)
                boxes, scores, cls = boxes[sel], scores[sel], cls[sel]
        boxes = boxes.copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0)
        return Detections.from_arrays(boxes, scores, cls, self._class_names)

    def _release(self) -> None:
        self.session = None

    def backend(self) -> str:
        friendly = {"CUDAExecutionProvider": "CUDA", "CPUExecutionProvider": "CPU",
                    "TensorrtExecutionProvider": "TensorRT"}.get(self.active_provider, self.active_provider)
        return f"ONNX Runtime {friendly} EP ({'FP16' if self.input_dtype == np.float16 else 'FP32'} graph)"
