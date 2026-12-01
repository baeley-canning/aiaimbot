"""Procedural "arena" scenes with exact ground truth.

The example project lets you verify the complete pipeline (annotation -> training -> detection -> tracking ->
prediction -> benchmarking) in minutes without collecting any data. Objects are simple game-like sprites on
cluttered backgrounds; the video contains objects with known, deliberately varied motion patterns (linear,
circular, zig-zag, accelerating, stop-and-go) and ground-truth identities, so tracking and prediction metrics
can be computed exactly.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visionlab.core.project import Annotation, Project

CLASSES = ["Target", "Friendly", "Enemy", "Vehicle"]


def render_background(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    base = rng.integers(30, 120, size=3)
    top = np.clip(base + rng.integers(-30, 30, size=3), 0, 255)
    grad = np.linspace(0, 1, h)[:, None, None]
    img = (top[None, None, :] * (1 - grad) + base[None, None, :] * grad).repeat(w, axis=1).astype(np.float32)
    img += rng.normal(0, 6, size=(h, w, 3))
    for _ in range(int(rng.integers(4, 14))):  # terrain blocks / clutter
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2, y2 = x1 + int(rng.integers(20, w // 3)), y1 + int(rng.integers(10, h // 4))
        col = tuple(int(c) for c in rng.integers(20, 160, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
    for _ in range(int(rng.integers(5, 20))):  # distractor lines
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(img, p1, p2, tuple(int(c) for c in rng.integers(40, 200, size=3)), int(rng.integers(1, 4)))
    return np.clip(cv2.GaussianBlur(img, (3, 3), 0), 0, 255).astype(np.uint8)


def draw_object(img: np.ndarray, cls: int, cx: float, cy: float, size: float, phase: float = 0.0) -> tuple[float, float, float, float]:
    """Draw a sprite and return its tight xyxy box."""
    s = size
    c = (int(cx), int(cy))
    if cls == 0:  # Target: concentric rings
        r = int(s / 2)
        for i, col in enumerate([(30, 30, 230), (240, 240, 240), (30, 30, 230), (240, 240, 240)]):
            cv2.circle(img, c, max(2, r - i * r // 4), col, -1, cv2.LINE_AA)
        return cx - r, cy - r, cx + r, cy + r
    if cls == 1:  # Friendly: green shield with white cross
        hw, hh = s * 0.4, s * 0.5
        pts = np.array([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh * 0.3], [cx, cy + hh],
                        [cx - hw, cy + hh * 0.3]], np.int32)
        cv2.fillPoly(img, [pts], (60, 190, 60), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (20, 90, 20), 2, cv2.LINE_AA)
        t = max(2, int(s * 0.08))
        cv2.line(img, (int(cx), int(cy - hh * 0.6)), (int(cx), int(cy + hh * 0.5)), (250, 250, 250), t)
        cv2.line(img, (int(cx - hw * 0.6), int(cy - hh * 0.1)), (int(cx + hw * 0.6), int(cy - hh * 0.1)), (250, 250, 250), t)
        return cx - hw, cy - hh, cx + hw, cy + hh
    if cls == 2:  # Enemy: red spiked diamond with eyes
        hw, hh = s * 0.45, s * 0.5
        pts = np.array([[cx, cy - hh], [cx + hw, cy], [cx, cy + hh], [cx - hw, cy]], np.int32)
        cv2.fillPoly(img, [pts], (40, 40, 200), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (10, 10, 90), 2, cv2.LINE_AA)
        e = max(2, int(s * 0.07))
        cv2.circle(img, (int(cx - hw * 0.3), int(cy - hh * 0.1)), e, (0, 230, 255), -1)
        cv2.circle(img, (int(cx + hw * 0.3), int(cy - hh * 0.1)), e, (0, 230, 255), -1)
        return cx - hw, cy - hh, cx + hw, cy + hh
    # Vehicle: blue body + wheels (wider than tall)
    hw, hh = s * 0.6, s * 0.3
    body_top = cy - hh
    cv2.rectangle(img, (int(cx - hw), int(body_top)), (int(cx + hw), int(cy + hh * 0.5)), (200, 120, 40), -1)
    cv2.rectangle(img, (int(cx - hw * 0.4), int(body_top - hh * 0.6)), (int(cx + hw * 0.3), int(body_top)), (220, 160, 80), -1)
    wr = max(3, int(hh * 0.55))
    for wx in (cx - hw * 0.6, cx + hw * 0.6):
        cv2.circle(img, (int(wx), int(cy + hh * 0.5)), wr, (25, 25, 25), -1, cv2.LINE_AA)
    return cx - hw, body_top - hh * 0.6, cx + hw, cy + hh * 0.5 + wr


def generate_image(rng: np.random.Generator, w: int = 640, h: int = 480, max_objects: int = 6,
                   negative_prob: float = 0.1) -> tuple[np.ndarray, list[tuple[int, tuple[float, float, float, float]]]]:
    img = render_background(rng, w, h)
    objects: list[tuple[int, tuple[float, float, float, float]]] = []
    if rng.random() < negative_prob:
        return img, objects
    placed: list[tuple[float, float, float, float]] = []
    for _ in range(int(rng.integers(1, max_objects + 1))):
        cls = int(rng.integers(0, len(CLASSES)))
        size = float(rng.uniform(28, 110))
        for _try in range(15):
            cx, cy = float(rng.uniform(size, w - size)), float(rng.uniform(size, h - size))
            box = (cx - size, cy - size, cx + size, cy + size)
            if all(box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3] for p in placed):
                placed.append(box)
                b = draw_object(img, cls, cx, cy, size)
                objects.append((cls, (max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3]))))
                break
    return img, objects


# ---------------------------------------------------------------------------------------------- video
@dataclass
class MovingObject:
    oid: int
    cls: int
    size: float
    pattern: str
    params: dict[str, float]

    def position(self, t: float, w: int, h: int) -> tuple[float, float]:
        p = self.params
        if self.pattern == "linear":  # bounce off walls
            x = p["x0"] + p["vx"] * t
            y = p["y0"] + p["vy"] * t
            return _bounce(x, self.size, w - self.size), _bounce(y, self.size, h - self.size)
        if self.pattern == "circle":
            a = p["w"] * t + p["phi"]
            return p["cx"] + p["r"] * math.cos(a), p["cy"] + p["r"] * math.sin(a)
        if self.pattern == "zigzag":  # constant horizontal speed, abrupt vertical reversals
            x = _bounce(p["x0"] + p["vx"] * t, self.size, w - self.size)
            period = p["period"]
            k = t % (2 * period)
            y = p["y0"] + p["amp"] * ((k / period) if k < period else (2 - k / period)) - p["amp"] / 2
            return x, y
        if self.pattern == "accel":  # speeds up and wraps around
            x = p["x0"] + p["v0"] * t + 0.5 * p["a"] * t * t
            span = w - 2 * self.size
            return self.size + (x - self.size) % span, p["y0"] + 25 * math.sin(t * 1.3)
        # stop-and-go
        cycle = t % 3.0
        moved = (t // 3.0) * 1.5 * p["v"] + (min(cycle, 1.5) * p["v"])
        return _bounce(p["x0"] + moved, self.size, w - self.size), p["y0"]


def _bounce(v: float, lo: float, hi: float) -> float:
    span = hi - lo
    if span <= 0:
        return lo
    k = (v - lo) % (2 * span)
    return lo + (k if k <= span else 2 * span - k)


def make_video(path: Path, seconds: float = 12.0, fps: int = 30, w: int = 960, h: int = 540, seed: int = 3) -> dict[str, Any]:
    """Render a video with ground-truth tracks. Returns {'frames': [[(id, cls, box), ...], ...], ...}."""
    rng = np.random.default_rng(seed)
    bg = render_background(rng, w, h)
    objs = [
        MovingObject(1, 2, 40, "linear", {"x0": 120, "y0": 100, "vx": 180, "vy": 110}),
        MovingObject(2, 1, 44, "circle", {"cx": w * 0.5, "cy": h * 0.5, "r": 170, "w": 0.9, "phi": 0.0}),
        MovingObject(3, 2, 36, "zigzag", {"x0": 80, "y0": h * 0.75, "vx": 140, "amp": 150, "period": 0.8}),
        MovingObject(4, 3, 50, "accel", {"x0": 100, "v0": 40, "a": 35, "y0": h * 0.2}),
        MovingObject(5, 0, 38, "stopgo", {"x0": 100, "y0": h * 0.9, "v": 160}),
        MovingObject(6, 1, 34, "linear", {"x0": w - 150, "y0": h - 120, "vx": -120, "vy": -160}),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open a video writer (mp4v)")
    frames: list[list[tuple[int, int, list[float]]]] = []
    n = int(seconds * fps)
    for f in range(n):
        t = f / fps
        img = bg.copy()
        # moving camera shake makes GMC meaningful
        dx, dy = 6 * math.sin(t * 0.7), 4 * math.cos(t * 0.5)
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        rec = []
        for o in objs:
            x, y = o.position(t, w, h)
            x, y = x + dx, y + dy
            b = draw_object(img, o.cls, x, y, o.size)
            rec.append((o.oid, o.cls, [round(v, 2) for v in b]))
        # a pillar that occludes objects passing behind it
        cv2.rectangle(img, (int(w * 0.62), 0), (int(w * 0.62) + 45, h), (70, 70, 80), -1)
        visible = [r for r in rec if not (r[2][0] > w * 0.62 - 5 and r[2][2] < w * 0.62 + 50)]
        frames.append(visible)
        writer.write(img)
    writer.release()
    gt = {"fps": fps, "width": w, "height": h, "classes": CLASSES, "frames": frames,
          "patterns": {o.oid: o.pattern for o in objs}, "object_classes": {o.oid: o.cls for o in objs}}
    path.with_suffix(".gt.json").write_text(json.dumps(gt), encoding="utf-8")
    return gt


def ground_truth_trajectories(gt: dict[str, Any]) -> dict[int, list[tuple[float, float, float]]]:
    out: dict[int, list[tuple[float, float, float]]] = {}
    fps = gt["fps"]
    for f, objs in enumerate(gt["frames"]):
        for oid, _cls, b in objs:
            out.setdefault(int(oid), []).append((f / fps, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    return out


# ---------------------------------------------------------------------------------------------- project
def create_example_project(parent_dir: Path, n_images: int = 240, seed: int = 0, with_video: bool = True,
                           name: str = "Example - Synthetic Arena") -> Project:
    rng = np.random.default_rng(seed)
    project = Project.create(parent_dir, name,
                             "Procedurally generated arena scenes with exact labels. Use it to verify training, "
                             "detection, tracking and prediction end-to-end.", CLASSES)
    class_ids = {c.name: c.id for c in project.list_classes()}
    with project.db.transaction():
        for i in range(n_images):
            img, objs = generate_image(rng)
            image_id, _ = project.add_image_array(img, f"arena_{i:04d}.jpg", source="synthetic")
            if image_id is None:
                continue
            if objs:
                project.add_annotations([
                    Annotation(image_id, class_ids[CLASSES[c]], b[0], b[1], b[2] - b[0], b[3] - b[1], source="synthetic")
                    for c, b in objs
                ])
            else:
                project.mark_negative(image_id)
    from visionlab.datasets.analysis import assign_splits

    assign_splits(project, 0.8, 0.15, 0.05, seed=seed)
    if with_video:
        video = project.media_dir / "arena_demo.mp4"
        gt = make_video(video)
        for oid, pts in ground_truth_trajectories(gt).items():
            project.save_trajectory(f"GT object {oid} ({gt['patterns'][oid]})", pts, source="synthetic_gt",
                                    class_name=CLASSES[gt["object_classes"][oid]],
                                    meta={"pattern": gt["patterns"][oid], "units": "pixels"})
        project.set_meta(demo_video=project.rel(video))
    project.log("example.created", {"images": n_images})
    return project
