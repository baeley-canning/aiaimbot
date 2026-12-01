"""Recognize screen-space UI elements in the standard Apex HUD."""
from __future__ import annotations

import numpy as np

from visionlab.models.base import Detections

# Sample the bright bevel and darker interior of each clipped minimap corner.
# Reference positions are for a 1080p HUD at its standard scale.
_CORNERS = np.array([[48, 48], [291, 48], [48, 291], [291, 291]])
_DIRECTIONS = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]])
_BEVEL = np.array([[1, 7], [2, 5], [4, 3], [6, 2], [10, 1], [16, 1]])
_INSIDE = np.array([[9, 9], [14, 10], [10, 15], [15, 15]])
_PROBES = _CORNERS[:, None, :] + _DIRECTIONS[:, None, :] * np.vstack((_BEVEL, _INSIDE))

# The active Summary tab has a light underline on the right of center.
# The compact recap adds a salmon underline. Post-match results use a wider tab strip.
_SUMMARY_X = np.arange(40, 192, 12)
_RECAP_X = np.arange(-72, 95, 12)
_RESULTS_TABS_X = np.arange(-380, 386, 24)
_SPECTATE_X = np.arange(-184, -12, 13)


def is_death_recap(image: np.ndarray) -> bool:
    """Recognize compact recap, post-match Summary and Live spectating tabs."""
    h, w = image.shape[:2]
    if h < 360 or w / h < 1.45:
        return False
    scale = h / 1080
    spectator_x = np.rint(w / 2 + _SPECTATE_X * scale).astype(int)
    body_y, stripe_y = np.rint(np.array([72, 81]) * scale).astype(int)
    blue, green, red = image[body_y, spectator_x].astype(np.int16).T
    stripe = image[stripe_y, spectator_x].min(axis=1)
    summary_body = image[body_y, spectator_x + round(200 * scale)].max(axis=1)
    spectator = (green >= blue + 12) & (green >= red + 35) & (stripe >= red + 70) & (summary_body <= 85)
    if spectator.mean() >= 0.85:
        return True
    summary_x = np.rint(w / 2 + _SUMMARY_X * scale).astype(int)
    summary_y = np.rint(np.array([75, 81, 90]) * scale).astype(int)
    above, line, below = image[summary_y[:, None], summary_x].min(axis=2).astype(np.int16)
    if ((line >= 145) & (line - np.maximum(above, below) >= 60)).mean() < 0.85:
        return False
    recap_x = np.rint(w / 2 + _RECAP_X * scale).astype(int)
    recap_y = np.rint(np.array([125, 131]) * scale).astype(int)
    background, stripe = image[recap_y[:, None], recap_x].astype(np.int16)
    salmon = (stripe[:, 2] - stripe[:, 0] >= 20) & (stripe[:, 1] - background[:, 1] >= 65)
    if salmon.mean() >= 0.8:
        return True
    results_x = np.rint(w / 2 + _RESULTS_TABS_X * scale).astype(int)
    background, stripe = image[recap_y[:, None], results_x].min(axis=2).astype(np.int16)
    return bool(((stripe >= 145) & (stripe - background >= 65)).mean() >= 0.85)


def filter_minimap(image: np.ndarray, dets: Detections) -> Detections:
    h, w = image.shape[:2]
    if not len(dets) or h < 360 or w / h < 1.45:
        return dets
    scale = h / 1080
    lo, hi = 48 * scale, 292 * scale
    left, top, right, bottom = dets.xyxy.T
    intersection = np.maximum(0, np.minimum(right, hi) - np.maximum(left, lo)) * np.maximum(
        0, np.minimum(bottom, hi) - np.maximum(top, lo))
    areas = np.maximum(1, (right - left) * (bottom - top))
    inside = intersection > 0.5 * areas
    if not inside.any():
        return dets
    coords = np.rint((_PROBES + 0.5) * scale - 0.5).astype(int)
    pixels = image[coords[:, :, 1], coords[:, :, 0]]
    white = (pixels.min(axis=2) > 155) & (np.ptp(pixels, axis=2) < 65)
    bevel = white[:, :len(_BEVEL)].sum(axis=1) >= 4
    interior = white[:, len(_BEVEL):].sum(axis=1) <= 2
    if (bevel & interior).sum() < 3:
        return dets
    return dets.select(~inside)
