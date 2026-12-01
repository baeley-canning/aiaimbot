"""Overlay rendering for detections, tracks, trajectories and predictions (OpenCV, BGR)."""
from __future__ import annotations

import colorsys
from collections.abc import Iterable

import cv2
import numpy as np

from visionlab.models.base import Detections
from visionlab.prediction.base import Prediction
from visionlab.tracking.base import Track, TrackOutput


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return b, g, r


def id_color(i: int) -> tuple[int, int, int]:
    hue = (i * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def label_color(label: str, palette: dict[str, str] | None = None) -> tuple[int, int, int]:
    if palette and label in palette:
        return hex_to_bgr(palette[label])
    if label.casefold() == "enemy":
        return (50, 50, 245)
    return id_color(sum(ord(c) for c in label))


def _text(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.5) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    y = max(th + 4, y)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 6, y + base - 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0) if lum > 150 else (255, 255, 255),
                1, cv2.LINE_AA)


def draw_detections(img: np.ndarray, dets: Detections, palette: dict[str, str] | None = None,
                    show_conf: bool = True, thickness: int = 2) -> np.ndarray:
    for i in range(len(dets)):
        x1, y1, x2, y2 = (int(round(v)) for v in dets.xyxy[i])
        label = dets.labels[i] if i < len(dets.labels) else str(dets.class_id[i])
        col = label_color(label, palette)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thickness, cv2.LINE_AA)
        _text(img, f"{label} {dets.confidence[i]:.2f}" if show_conf else label, (x1, y1), col)
    return img


def draw_tracks(img: np.ndarray, tracks: Iterable[TrackOutput], history: dict[int, Track] | None = None,
                trail: int = 40, show_velocity: bool = True) -> np.ndarray:
    for t in tracks:
        col = label_color(t.label) if t.label.casefold() == "enemy" else id_color(t.track_id)
        x1, y1, x2, y2 = (int(round(v)) for v in t.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if t.observed else 1, cv2.LINE_AA)
        _text(img, f"#{t.track_id} {t.label}", (x1, y1), col)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if history and t.track_id in history:
            pts = [p.center for p in list(history[t.track_id].history)[-trail:]]
            if len(pts) > 1:
                arr = np.array(pts, np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [arr], False, col, 2, cv2.LINE_AA)
        if show_velocity:
            vx, vy = t.velocity
            end = (int(cx + vx * 0.25), int(cy + vy * 0.25))  # arrow = displacement over 0.25 s
            cv2.arrowedLine(img, (cx, cy), end, (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.25)
    return img


def draw_predictions(img: np.ndarray, preds: dict[int, list[Prediction]], prob: float = 0.68) -> np.ndarray:
    for tid, plist in preds.items():
        col = id_color(tid)
        prev = None
        for p in plist:
            c = (int(p.x), int(p.y))
            a, b, ang = p.ellipse(prob)
            if a < 2000 and b < 2000:
                cv2.ellipse(img, c, (max(1, int(a)), max(1, int(b))), ang, 0, 360, col, 1, cv2.LINE_AA)
            cv2.circle(img, c, 3, col, -1, cv2.LINE_AA)
            if prev:
                cv2.line(img, prev, c, col, 1, cv2.LINE_AA)
            prev = c
    return img


def draw_hud(img: np.ndarray, lines: list[str]) -> np.ndarray:
    y = 22
    for line in lines:
        cv2.putText(img, line, (11, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 245), 1, cv2.LINE_AA)
        y += 22
    return img
