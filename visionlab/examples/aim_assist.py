"""Pixel-driven aim assist in a standalone synthetic arena."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from visionlab.examples.synthetic import draw_object, render_background

WIDTH, HEIGHT = 640, 400
CENTER = np.array([WIDTH / 2, HEIGHT / 2])
FPS = 60


@dataclass
class AimAssist:
    radius: float = 140
    strength: float = 0.30
    lead_frames: int = 6
    previous: np.ndarray | None = None
    velocity: np.ndarray | None = None

    def update(self, frame: np.ndarray, aim: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        mask = cv2.inRange(frame, (35, 35, 190), (50, 50, 210))
        _, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        candidates = centroids[1:][stats[1:, cv2.CC_STAT_AREA] >= 80]
        candidates = candidates[np.linalg.norm(candidates - aim, axis=1) <= self.radius]
        if not len(candidates):
            self.previous = self.velocity = None
            return aim, None

        anchor = aim if self.previous is None else self.previous
        target = candidates[np.argmin(np.linalg.norm(candidates - anchor, axis=1))]
        if self.previous is None or np.linalg.norm(target - self.previous) > 24:
            self.velocity = np.zeros(2)
        else:
            self.velocity = 0.65 * self.velocity + 0.35 * (target - self.previous)
        self.previous = target
        desired = target + self.velocity * self.lead_frames
        return aim + self.strength * (desired - aim), desired


def target_position(index: int) -> tuple[float, float]:
    t = index / FPS
    return 320 + 100 * math.sin(1.6 * t), 200 + 65 * math.sin(2.3 * t)


def arena_frame(background: np.ndarray, index: int) -> np.ndarray:
    frame = background.copy()
    draw_object(frame, 1, 360, 100, 42)
    draw_object(frame, 3, 140, 285, 48)
    draw_object(frame, 2, *target_position(index), 48)
    return frame


def benchmark(background: np.ndarray) -> None:
    tracking = AimAssist(lead_frames=0)
    prediction = AimAssist()
    tracking_aim = prediction_aim = CENTER.copy()
    errors = []
    detections = 0
    started = perf_counter()
    for index in range(360):
        frame = arena_frame(background, index)
        tracking_aim, detected = tracking.update(frame, tracking_aim)
        prediction_aim, _ = prediction.update(frame, prediction_aim)
        detections += detected is not None
        # Ground truth is used only to score the outputs against a future frame.
        future = np.array(target_position(index + prediction.lead_frames))
        errors.append([np.linalg.norm(aim - future) for aim in (CENTER, tracking_aim, prediction_aim)])
    baseline, tracked, predicted = np.mean(errors, axis=0)
    print(f"Target detected in {detections}/360 frames")
    print(f"Mean error against target six frames later: {baseline:.1f} px fixed, "
          f"{tracked:.1f} px tracking, {predicted:.1f} px tracking with lead")
    print(f"Render and both detection passes: {perf_counter() - started:.2f} s total")
    if detections != 360 or not predicted < tracked < baseline:
        raise SystemExit("Aim assist benchmark failed")


def point(position: np.ndarray) -> tuple[int, int]:
    return round(float(position[0])), round(float(position[1]))


def preview(background: np.ndarray) -> None:
    window = "VisionLab Target Lab"
    assist = AimAssist()
    aim = CENTER.copy()
    enabled, lead, index = True, True, 0
    try:
        while True:
            frame = arena_frame(background, index)
            desired = None
            if enabled:
                aim, desired = assist.update(frame, aim)
            cv2.circle(frame, point(aim), round(assist.radius), (185, 166, 139), 1, cv2.LINE_AA)
            cv2.drawMarker(frame, point(aim), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
            if desired is not None:
                cv2.circle(frame, point(desired), 5, (80, 220, 245), 1, cv2.LINE_AA)
            overlay = np.full((57, WIDTH, 3), (28, 24, 21), dtype=np.uint8)
            status = f"Tracking {'on' if enabled else 'off'}   |   Lead {'on' if lead else 'off'}"
            cv2.putText(overlay, status, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 235, 222), 1)
            cv2.putText(overlay, "Space  Toggle tracking     L  Toggle lead     Esc  Exit",
                        (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 184, 175), 1)
            cv2.imshow(window, np.vstack((frame, overlay)))
            key = cv2.waitKey(round(1000 / FPS)) & 0xFF
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                enabled = not enabled
                aim = CENTER.copy()
                assist = AimAssist(lead_frames=6 if lead else 0)
            if key == ord("l"):
                lead = not lead
                assist.lead_frames = 6 if lead else 0
            index += 1
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Measure tracking without opening a window.")
    args = parser.parse_args()
    background = render_background(np.random.default_rng(42), WIDTH, HEIGHT)
    if args.benchmark:
        benchmark(background)
    else:
        preview(background)


if __name__ == "__main__":
    main()
