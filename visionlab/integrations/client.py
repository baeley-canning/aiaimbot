"""Tiny HTTP client for the local API (useful from other Python processes or as a reference implementation)."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import requests


class VisionLabClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 10.0) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.http = requests.Session()

    @staticmethod
    def _encode(frame_bgr: np.ndarray, quality: int = 90) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("could not encode frame")
        return buf.tobytes()

    def health(self) -> dict[str, Any]:
        return self.http.get(f"{self.base}/health", timeout=self.timeout).json()

    def load(self, architecture: str, weights: str | None = None, variant: str | None = None, **kw: Any) -> dict[str, Any]:
        r = self.http.post(f"{self.base}/load", json={"architecture": architecture, "weights": weights, "variant": variant, **kw},
                           timeout=300)
        r.raise_for_status()
        return r.json()

    def detect(self, frame_bgr: np.ndarray, conf: float = 0.25, prompt: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"conf": conf}
        if prompt:
            params["prompt"] = prompt
        r = self.http.post(f"{self.base}/detect", params=params, data=self._encode(frame_bgr),
                           headers={"content-type": "image/jpeg"}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def track(self, frame_bgr: np.ndarray, session_id: str = "default", conf: float = 0.25, tracker: str = "bytetrack",
              predictor: str | None = "kalman_cv", timestamp: float | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"session_id": session_id, "conf": conf, "tracker": tracker}
        if predictor:
            params["predictor"] = predictor
        if timestamp is not None:
            params["timestamp"] = timestamp
        r = self.http.post(f"{self.base}/track", params=params, data=self._encode(frame_bgr),
                           headers={"content-type": "image/jpeg"}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def reset(self, session_id: str = "default") -> None:
        self.http.post(f"{self.base}/reset", params={"session_id": session_id}, timeout=self.timeout)
