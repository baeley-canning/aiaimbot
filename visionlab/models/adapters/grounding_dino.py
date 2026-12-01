"""Grounding DINO adapter (IDEA Research, Apache-2.0) via native Hugging Face transformers classes.

Zero-shot, text-prompted detection - used for AI-assisted annotation. Verified against transformers 5.24.1:
``AutoModelForZeroShotObjectDetection`` + ``processor.post_process_grounded_object_detection(outputs, input_ids,
threshold=, text_threshold=, target_sizes=)``.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import cv2
import numpy as np

from visionlab.models.base import Capability, DetectorAdapter, Detections, ModelInfo, VariantInfo
from visionlab.models.registry import register

log = logging.getLogger(__name__)


def parse_prompt(prompt: str | None) -> list[str]:
    """Split a prompt such as ``"human characters wearing armour. vehicle"`` into phrases."""
    if not prompt:
        return []
    parts = re.split(r"[.\n;,]+", prompt)
    seen: list[str] = []
    for p in parts:
        p = " ".join(p.strip().lower().split())
        if p and p not in seen:
            seen.append(p)
    return seen


def match_phrase(label: str, phrases: list[str]) -> int:
    label = label.strip().lower()
    if label in phrases:
        return phrases.index(label)
    best, best_score = -1, 0.0
    lw = set(label.split())
    for i, p in enumerate(phrases):
        pw = set(p.split())
        score = len(lw & pw) / max(1, len(pw | lw))
        if label and (label in p or p in label):
            score = max(score, 0.75)
        if score > best_score:
            best, best_score = i, score
    return best


def nms_per_class(det: Detections, iou: float) -> Detections:
    if len(det) <= 1:
        return det
    keep: list[int] = []
    for c in np.unique(det.class_id):
        idx = np.nonzero(det.class_id == c)[0]
        boxes = det.xyxy[idx]
        boxes_xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
        sel = cv2.dnn.NMSBoxes(boxes_xywh, det.confidence[idx].tolist(), 0.0, iou)
        keep.extend(int(idx[i]) for i in np.array(sel).reshape(-1))
    return det.select(np.array(sorted(keep), dtype=int))


@register
class GroundingDINOAdapter(DetectorAdapter):
    info = ModelInfo(
        key="grounding_dino",
        name="Grounding DINO (IDEA Research)",
        family="Open-vocabulary detection transformer",
        description=("Finds objects described in free text (e.g. 'human characters wearing armour'). Slow compared "
                     "with YOLO26/RF-DETR but needs no training - ideal for bootstrapping annotations."),
        variants=(
            VariantInfo("tiny", "Grounding DINO Tiny (~0.7 GB download)", 800, 172.0, "IDEA-Research/grounding-dino-tiny"),
            VariantInfo("base", "Grounding DINO Base (~0.9 GB download)", 800, 233.0, "IDEA-Research/grounding-dino-base"),
        ),
        capabilities=frozenset({Capability.DETECT, Capability.OPEN_VOCAB, Capability.FP16}),
        license="Apache-2.0",
        homepage="https://huggingface.co/IDEA-Research/grounding-dino-tiny",
        requires=("transformers", "torch"),
        training_note=("Grounding DINO runs zero-shot in VisionLab. Hugging Face transformers ships no supported "
                       "fine-tuning recipe for it, so use it to pre-label data, review the boxes, then train "
                       "RF-DETR or YOLO26 on the verified dataset."),
        default_variant="tiny",
    )

    text_threshold = 0.25

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self.processor: Any = None

    def load(self, weights: str | None = None, variant: str | None = None, device: str = "cuda:0",
             precision: str = "fp16", **kwargs: Any) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        from visionlab.core.settings import get_settings

        v = self.info.variant(variant)
        model_id = weights or v.pretrained_weights
        kw: dict[str, Any] = {}
        if get_settings().hf_cache_dir:
            kw["cache_dir"] = get_settings().hf_cache_dir
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, **kw).to(device).eval()
        self.weights, self.variant, self.device = model_id, v.key, device
        self.precision = "fp16" if precision == "fp16" and device.startswith("cuda") else "fp32"
        self.imgsz = v.native_imgsz
        self._class_names = []
        self._torch = torch
        self._loaded = True

    def _predict(self, image: np.ndarray, conf: float, iou: float, imgsz: int | None, prompt: str | None) -> Detections:
        from PIL import Image

        torch = self._torch
        phrases = parse_prompt(prompt)
        if not phrases:
            raise ValueError("Grounding DINO needs a text prompt, e.g. 'person. car. enemy character'")
        h, w = image.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        text = ". ".join(phrases) + "."
        inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
        use_amp = self.precision == "fp16"
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], threshold=conf, text_threshold=self.text_threshold, target_sizes=[(h, w)]
        )[0]
        boxes = res["boxes"].float().cpu().numpy() if len(res["boxes"]) else np.zeros((0, 4), np.float32)
        scores = res["scores"].float().cpu().numpy() if len(res["scores"]) else np.zeros((0,), np.float32)
        labels = res.get("text_labels") or res.get("labels") or []
        labels = [str(lb) for lb in labels]
        cls = [match_phrase(lb, phrases) for lb in labels]
        self._class_names = phrases
        out_labels = [phrases[c] if c >= 0 else lb for c, lb in zip(cls, labels, strict=True)]
        det = Detections(boxes.astype(np.float32), scores.astype(np.float32), np.array(cls, np.int32), out_labels)
        det = det.select(det.class_id >= 0) if len(det) else det
        return nms_per_class(det, iou)

    def _release(self) -> None:
        self.model = None
        self.processor = None

    def backend(self) -> str:
        dev = "CUDA" if self.device.startswith("cuda") else "CPU"
        return f"PyTorch {dev} {'FP16 autocast' if self.precision == 'fp16' else 'FP32'} (transformers)"
