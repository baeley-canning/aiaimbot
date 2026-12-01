"""Florence-2 adapter (Microsoft, MIT) using the native transformers ``Florence2ForConditionalGeneration``.

Florence-2 is a generative vision-language model: it *writes* boxes as location tokens. Consequences that the
rest of VisionLab respects:
* there are **no confidence scores** (``provides_scores = False``); every box is an unverified suggestion
* with a prompt we run ``<OPEN_VOCABULARY_DETECTION>`` once per phrase; without one we run ``<OD>``
Verified against transformers 5.24.1 and the ``florence-community`` converted checkpoints.
"""
from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from visionlab.models.adapters.grounding_dino import nms_per_class, parse_prompt
from visionlab.models.base import Capability, DetectorAdapter, Detections, ModelInfo, VariantInfo
from visionlab.models.registry import register

log = logging.getLogger(__name__)


@register
class Florence2Adapter(DetectorAdapter):
    info = ModelInfo(
        key="florence2",
        name="Florence-2 (Microsoft)",
        family="Vision-language foundation model (seq2seq)",
        description=("Unified captioning/grounding model. Detects generic objects with <OD> or locates a described "
                     "phrase. Boxes have no confidence scores, so all output goes to manual review."),
        variants=(
            VariantInfo("base", "Florence-2 Base (0.23B, ~0.5 GB)", 768, 230.0, "florence-community/Florence-2-base"),
            VariantInfo("large", "Florence-2 Large (0.77B, ~1.5 GB)", 768, 770.0, "florence-community/Florence-2-large"),
        ),
        capabilities=frozenset({Capability.DETECT, Capability.OPEN_VOCAB, Capability.FP16}),
        license="MIT",
        homepage="https://huggingface.co/florence-community",
        requires=("transformers", "torch"),
        training_note=("Florence-2 is used zero-shot. Fine-tuning requires custom seq2seq training code that is not "
                       "part of an official, supported package; use it to pre-label data instead."),
        default_variant="base",
    )
    provides_scores = False

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self.processor: Any = None

    def load(self, weights: str | None = None, variant: str | None = None, device: str = "cuda:0",
             precision: str = "fp16", **kwargs: Any) -> None:
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        from visionlab.core.settings import get_settings

        v = self.info.variant(variant)
        model_id = weights or v.pretrained_weights
        self.precision = "fp16" if precision == "fp16" and device.startswith("cuda") else "fp32"
        self._dtype = torch.float16 if self.precision == "fp16" else torch.float32
        kw: dict[str, Any] = {}
        if get_settings().hf_cache_dir:
            kw["cache_dir"] = get_settings().hf_cache_dir
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.model = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=self._dtype, **kw).to(device).eval()
        self.weights, self.variant, self.device = model_id, v.key, device
        self.imgsz = v.native_imgsz
        self._torch = torch
        self._loaded = True

    def _run_task(self, pil: Any, task: str, text: str = "") -> dict[str, Any]:
        torch = self._torch
        inputs = self.processor(text=task + text, images=pil, return_tensors="pt").to(self.device, self._dtype)
        with torch.inference_mode():
            ids = self.model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                      max_new_tokens=1024, num_beams=3, do_sample=False)
        decoded = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(decoded, task=task, image_size=(pil.width, pil.height))
        return parsed.get(task, parsed) if isinstance(parsed, dict) else {}

    def _predict(self, image: np.ndarray, conf: float, iou: float, imgsz: int | None, prompt: str | None) -> Detections:
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        phrases = parse_prompt(prompt)
        boxes: list[list[float]] = []
        cls: list[int] = []
        labels: list[str] = []
        if phrases:
            for i, phrase in enumerate(phrases):
                res = self._run_task(pil, "<OPEN_VOCABULARY_DETECTION>", phrase)
                for b in res.get("bboxes", []) or []:
                    boxes.append([float(x) for x in b])
                    cls.append(i)
                    labels.append(phrase)
            self._class_names = phrases
        else:
            res = self._run_task(pil, "<OD>")
            names: list[str] = []
            for b, lb in zip(res.get("bboxes", []) or [], res.get("labels", []) or [], strict=False):
                lb = str(lb).strip().lower()
                if lb not in names:
                    names.append(lb)
                boxes.append([float(x) for x in b])
                cls.append(names.index(lb))
                labels.append(lb)
            self._class_names = names
        if not boxes:
            return Detections.empty()
        det = Detections(np.array(boxes, np.float32).reshape(-1, 4), np.ones(len(boxes), np.float32),
                         np.array(cls, np.int32), labels)
        return nms_per_class(det, iou)

    def _release(self) -> None:
        self.model = None
        self.processor = None

    def backend(self) -> str:
        dev = "CUDA" if self.device.startswith("cuda") else "CPU"
        return f"PyTorch {dev} {self.precision.upper()} (transformers generate)"
