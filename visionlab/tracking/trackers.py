"""Tracker implementations.

* **ByteTrack** (Zhang et al., ECCV 2022) - two-stage association that also uses low-confidence
  detections to keep tracks alive through partial occlusion.
* **BoT-SORT** (Aharon et al., 2022) - ByteTrack + camera-motion compensation + appearance re-ID.
  The appearance embedding here is a normalised HSV colour histogram of the box crop: cheap, needs no
  extra model, and works well for visually distinct game objects. A deep ReID network can be plugged in by
  overriding :meth:`BoTSORTTracker.embed`.
* **SORT** (Bewley et al., 2016) - single-stage Kalman + Hungarian IoU baseline.
* **Centroid** - nearest-centroid matching with no motion model (a deliberately simple custom baseline).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from visionlab.models.base import Detections
from visionlab.tracking.base import BaseTracker, Track, TrackState
from visionlab.tracking.kalman import KalmanBoxFilter, StaticBoxModel
from visionlab.tracking.matching import centroid_distance, iou_matrix, linear_assignment


def _class_gate(cost: np.ndarray, track_cls: np.ndarray, det_cls: np.ndarray, penalty: float = 1.0) -> np.ndarray:
    """Add ``penalty`` to the cost of class-mismatched pairs (>= 1.0 makes it a hard gate).

    A *soft* penalty matters in practice: real detectors flicker between similar classes (Friendly/Enemy...) and a
    hard gate turns every flicker into a broken track and an ID switch. Measured on the example video with 10%
    simulated label flips: hard gate 111 ID switches, soft penalty 0.3 -> a handful.
    """
    if cost.size == 0:
        return cost
    mismatch = track_cls[:, None] != det_cls[None, :]
    cost = cost.copy()
    cost[mismatch] += 1e3 if penalty >= 1.0 else penalty
    return cost


@dataclass(frozen=True)
class _WeakCandidate:
    box: np.ndarray
    class_id: int
    confidences: tuple[float, ...]


class ByteTrackTracker(BaseTracker):
    name = "bytetrack"
    description = "ByteTrack: two-stage IoU association using high- and low-confidence detections."

    def reset(self) -> None:
        super().reset()
        self.kf = KalmanBoxFilter()
        self._weak_candidates: list[_WeakCandidate] = []
        self._weak_updated_at: float | None = None

    # hooks for subclasses ------------------------------------------------------------------
    def _before_association(self, frame: np.ndarray | None, tracks: list[Track]) -> None:
        pass

    def _det_features(self, frame: np.ndarray | None, boxes: np.ndarray) -> list[np.ndarray | None]:
        return [None] * len(boxes)

    def _cost(self, tracks: list[Track], boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray,
              feats: list[np.ndarray | None], fuse: bool) -> np.ndarray:
        if not tracks or len(boxes) == 0:
            return np.zeros((len(tracks), len(boxes)))
        ious = iou_matrix(np.array([t.box for t in tracks]), boxes)
        cost = 1.0 - (ious * scores[None, :] if fuse else ious)
        if self.config.class_aware:
            cost = _class_gate(cost, np.array([t.class_id for t in tracks]), cls, self.config.class_penalty)
        return cost

    # main step ---------------------------------------------------------------------------
    def _update(self, dets: Detections, frame: np.ndarray | None) -> None:
        cfg = self.config
        boxes = dets.xyxy.astype(np.float64)
        scores = dets.confidence.astype(np.float64)
        cls = dets.class_id
        labels = dets.labels
        high = np.nonzero(scores >= cfg.high_thresh)[0]
        low = np.nonzero((scores >= cfg.low_thresh) & (scores < cfg.high_thresh))[0]

        confirmed = [t for t in self.tracks if t.state == TrackState.CONFIRMED]
        lost = [t for t in self.tracks if t.state == TrackState.LOST]
        tentative = [t for t in self.tracks if t.state == TrackState.TENTATIVE]
        pool = confirmed + lost
        for t in pool + tentative:
            t.predict()
        self._before_association(frame, pool + tentative)
        feats_all = self._det_features(frame, boxes)

        def upd(track: Track, i: int) -> None:
            track.update(boxes[i], scores[i], int(cls[i]), labels[i], self.frame_idx, self._t, cfg.min_hits,
                         feats_all[i], cfg.feature_ema)
            if scores[i] >= cfg.new_track_thresh:
                track.reacquire_from_observed_size = False

        # 1) high-confidence detections vs confirmed + lost tracks
        cost = self._cost(pool, boxes[high], scores[high], cls[high], [feats_all[i] for i in high], cfg.fuse_score)
        matches, u_pool, u_high = linear_assignment(cost, cfg.match_thresh)
        for ti, di in matches:
            upd(pool[ti], int(high[di]))

        # 2) remaining *confirmed* tracks vs low-confidence detections (IoU only)
        remaining = [pool[i] for i in u_pool if pool[i].state == TrackState.CONFIRMED]
        cost2 = np.zeros((len(remaining), len(low)))
        if remaining and len(low):
            cost2 = 1.0 - iou_matrix(np.array([t.box for t in remaining]), boxes[low])
            if cfg.class_aware:
                cost2 = _class_gate(cost2, np.array([t.class_id for t in remaining]), cls[low], cfg.class_penalty)
        m2, u_rem, u_low = linear_assignment(cost2, cfg.second_match_thresh)
        for ti, di in m2:
            upd(remaining[ti], int(low[di]))

        # A fast pan can move a valid detection outside the predicted box in one frame.
        # Try both the prediction and the last observation before discarding the ID.
        unmatched = [remaining[i] for i in u_rem] + [pool[i] for i in u_pool if pool[i].state == TrackState.LOST]
        rescue = np.r_[high[u_high], low[u_low]]
        weak_indices = low[u_low]
        cost = self._motion_cost(unmatched, boxes[rescue], cls[rescue])
        for i, track in enumerate(unmatched):
            if track.time_since_update > 2:
                weak_cost = cost[i, len(u_high):]
                if cfg.recover_weak_tracks and 0 < self._t - track.last_t <= .20:
                    # At high frame rates three misses can still be a brief interruption. Keep
                    # the ID only when a same-class box overlaps its last actual observation.
                    overlap = iou_matrix([track.history[-1].box], boxes[weak_indices])[0]
                    close = (overlap >= .40) & (cls[weak_indices] == track.class_id) & (scores[weak_indices] >= .17)
                    weak_cost[~close] = np.inf
                else:
                    weak_cost[:] = np.inf
        if cfg.recover_weak_tracks and len(weak_indices) >= 2 and sum(0 <= self._t - tr.last_t <= .20 for tr in pool) >= 2:
            self._rank_ambiguous_weak_matches(unmatched, cost, len(u_high), boxes[weak_indices], scores[weak_indices],
                                             cls[weak_indices])
        matches, missed, unused = linear_assignment(cost, 1.0)
        for ti, di in matches:
            upd(unmatched[ti], int(rescue[di]))
        for ti in missed:
            unmatched[ti].mark_lost()

        # 3) tentative tracks vs leftover high detections
        left = rescue[[i for i in unused if i < len(u_high)]]
        weak = rescue[[i for i in unused if i >= len(u_high)]]
        weak = weak[scores[weak] >= 0.30]
        cost3 = self._cost(tentative, boxes[left], scores[left], cls[left], [feats_all[i] for i in left], cfg.fuse_score)
        m3, u_tent, u_left = linear_assignment(cost3, cfg.tentative_match_thresh)
        for ti, di in m3:
            upd(tentative[ti], int(left[di]))
        still_tentative = [tentative[i] for i in u_tent]
        left = left[u_left]
        cost = self._motion_cost(still_tentative, boxes[left], cls[left])
        matches, u_tent, u_left = linear_assignment(cost, 0.8)
        for ti, di in matches:
            upd(still_tentative[ti], int(left[di]))
        probation = [still_tentative[i] for i in u_tent]
        # One strong observation can be followed by a weaker one as the target
        # turns or crosses an effect. Confirm only a close, same-class match.
        if probation and len(weak):
            cost = 1.0 - iou_matrix([track.box for track in probation], boxes[weak])
            cost = _class_gate(cost, np.array([track.class_id for track in probation]), cls[weak])
            matches, unmatched_tentative, _ = linear_assignment(cost, 0.55)
            for ti, di in matches:
                upd(probation[ti], int(weak[di]))
            probation = [probation[i] for i in unmatched_tentative]
        for track in probation:
            track.mark_removed()

        # 4) new tracks
        for di in u_left:
            i = int(left[di])
            if scores[i] >= cfg.new_track_thresh:
                self._spawn(boxes[i], scores[i], int(cls[i]), labels[i], self.kf, feats_all[i])

        if cfg.recover_weak_tracks and frame is not None:
            self._recover_weak_tracks(boxes, scores, cls, labels, feats_all, frame.shape[0])

    def _rank_ambiguous_weak_matches(self, tracks: list[Track], cost: np.ndarray, high_count: int,
                                     boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> None:
        """Distinguish nearby weak boxes using height and confidence alongside motion."""
        heights = np.maximum(1, boxes[:, 3] - boxes[:, 1])
        for track, row in zip(tracks, cost, strict=True):
            if self._t - track.last_t > .20 or (row[:high_count] <= 1).any():
                continue
            weak_cost = row[high_count:]
            plausible = (weak_cost <= 1) & (classes == track.class_id)
            if np.count_nonzero(plausible) < 2:
                continue
            previous = np.asarray(track.history[-1].box)
            size = np.maximum(1, previous[2:] - previous[:2])
            plausible &= centroid_distance([previous], boxes)[0] <= np.linalg.norm(size)
            if np.count_nonzero(plausible) < 2:
                continue
            height_ratio = np.minimum(heights[plausible] / size[1], size[1] / heights[plausible])
            weak_cost[plausible] = (.40 * weak_cost[plausible] + .35 * (1 - height_ratio)
                                    + .25 * (1 - scores[plausible]))

    def _recover_weak_tracks(self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                             labels: list[str], features: list[np.ndarray | None], height: int) -> None:
        """Admit weak small-player boxes when distinct recent frames agree on class and position."""
        if self._weak_updated_at is not None:
            gap = self._t - self._weak_updated_at
            if gap <= 0:
                return
            if gap > .16:
                self._weak_candidates.clear()
        self._weak_updated_at = self._t
        widths, heights = (boxes[:, 2:] - boxes[:, :2]).T
        narrow = heights >= 1.08 * widths
        active_classes = {tr.class_id for tr in self.tracks if tr.state == TrackState.CONFIRMED and tr.observed_this_frame}
        secondary = ((heights >= .90 * widths) & (scores >= .40) & np.isin(classes, list(active_classes))
                     & (self.config.min_hits <= 2))
        eligible = np.flatnonzero(
            (scores >= max(.14, self.config.low_thresh)) & (scores < self.config.new_track_thresh)
            & (heights >= .018 * height) & (heights <= .135 * height) & (narrow | secondary)
        )
        # A current observation already used by the regular tracker cannot also start a weak track.
        used = [tr.history[-1].box for tr in self.tracks
                if tr.last_frame == self.frame_idx and tr.state != TrackState.REMOVED]
        if used:
            eligible = eligible[(iou_matrix(boxes[eligible], used) < .50).all(axis=1)]

        previous = self._weak_candidates
        previous_boxes = np.asarray([candidate.box for candidate in previous]).reshape(-1, 4)
        overlap = iou_matrix(previous_boxes, boxes[eligible])
        previous_scores = np.asarray([candidate.confidences[-1] for candidate in previous])[:, None]
        previous_sizes = np.linalg.norm(previous_boxes[:, 2:] - previous_boxes[:, :2], axis=1)[:, None]
        close = centroid_distance(previous_boxes, boxes[eligible]) <= .45 * previous_sizes
        # A separate player can confirm sooner if both observations are strong and close in position.
        two_hits = ((overlap >= .22) & close & secondary[eligible] & (previous_scores >= .22)
                    & (previous_scores + scores[eligible] >= .71))
        cost = np.where(two_hits, np.minimum(1 - overlap, .66), 1 - overlap)
        cost[~narrow[eligible] & ~two_hits] = np.inf
        cost = _class_gate(cost, np.array([c.class_id for c in previous]), classes[eligible])
        matches, _, unmatched = linear_assignment(cost, .68)
        pending = []
        qualified: dict[int, int] = {}
        required_hits = max(3, self.config.min_hits)
        for previous_index, candidate_index in matches:
            index = int(eligible[candidate_index])
            confidence = (*previous[previous_index].confidences, float(scores[index]))[-required_hits:]
            if two_hits[previous_index, candidate_index]:
                qualified[index] = 2
            elif len(confidence) == required_hits and sum(confidence) >= required_hits * .26:
                qualified[index] = required_hits
            else:
                pending.append(_WeakCandidate(boxes[index], int(classes[index]), confidence))
        pending.extend(_WeakCandidate(boxes[i], int(classes[i]), (float(scores[i]),))
                       for i in eligible[unmatched] if narrow[i])
        self._weak_candidates = pending
        if not qualified:
            return

        # Reuse a recently lost ID before creating a second identity for the same player.
        lost = [tr for tr in self.tracks if tr.state == TrackState.LOST and 0 < self._t - tr.last_t <= .36]
        indices = list(qualified)
        cost = self._motion_cost(lost, boxes[indices], classes[indices])
        cost = _class_gate(cost, np.array([tr.class_id for tr in lost]), classes[indices])
        matches, _, unused = linear_assignment(cost, .48)
        for ti, di in matches:
            index = indices[di]
            lost[ti].update(boxes[index], scores[index], int(classes[index]), labels[index], self.frame_idx, self._t,
                            self.config.min_hits, features[index], self.config.feature_ema)
        for di in unused:
            index = indices[di]
            track = self._spawn(boxes[index], scores[index], int(classes[index]), labels[index], self.kf, features[index])
            track.hits = qualified[index]
            track.state = TrackState.CONFIRMED
            track.reacquire_from_observed_size = track.hits == 2

    def _motion_cost(self, tracks: list[Track], boxes: np.ndarray, classes: np.ndarray) -> np.ndarray:
        cfg = self.config
        if cfg.reacquire_radius <= 0 or not tracks or not len(boxes):
            return np.full((len(tracks), len(boxes)), np.inf)
        predicted = np.array([track.box for track in tracks])
        previous = np.array([
            track.history[-1].box if track.history else box
            for track, box in zip(tracks, predicted, strict=True)
        ])
        sizes = np.maximum(previous[:, 2:] - previous[:, :2], 1)
        other_sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
        diagonals = np.linalg.norm(sizes, axis=1)[:, None]
        candidate_diagonals = np.linalg.norm(other_sizes, axis=1)[None, :]
        gap = np.array([track.time_since_update for track in tracks], float)
        recent = gap[:, None] <= 2
        # Allow for zoom once a track has enough evidence. A newly confirmed second
        # player uses its measured size so a larger effect cannot widen the search.
        needs_confirmation = np.asarray([track.reacquire_from_observed_size for track in tracks])[:, None]
        extent = np.where(recent & ~needs_confirmation, np.maximum(diagonals, candidate_diagonals), diagonals)
        radius = extent * np.minimum(cfg.reacquire_radius * (1 + 0.1 * gap[:, None]), 4)
        distance = centroid_distance(predicted, boxes)
        distance = np.where(recent, np.minimum(distance, centroid_distance(previous, boxes)), distance)
        cost = distance / radius
        # Reject abrupt changes in scale that are more likely a different object.
        ratios = sizes[:, None, :] / other_sizes[None, :, :]
        similarly_sized = (ratios.max(axis=2) <= 3) & (ratios.min(axis=2) >= 1 / 3)
        if cfg.recover_weak_tracks:
            # A detection can contract abruptly when a visual effect clears.
            # Retain the established ID for a compact box inside its last observation.
            established = np.array([track.hits >= 4 and 0 < self._t - track.last_t <= .12 for track in tracks])[:, None]
            compact = (ratios[:, :, 0] > 3) & (ratios[:, :, 1] >= 1.2) & (ratios[:, :, 1] <= 3.5)
            enclosed = ((boxes[None, :, :2] >= previous[:, None, :2])
                        & (boxes[None, :, 2:] <= previous[:, None, 2:])).all(axis=2)
            offset = centroid_distance(previous, boxes) / diagonals
            same_class = np.array([track.class_id for track in tracks])[:, None] == classes
            contracts = established & compact & enclosed & same_class & (offset <= .22) & ~needs_confirmation
            cost[contracts] = offset[contracts]
            similarly_sized |= contracts
        cost[~similarly_sized] = np.inf
        if cfg.class_aware:
            cost = _class_gate(cost, np.array([track.class_id for track in tracks]), classes, cfg.class_penalty)
        return cost


class BoTSORTTracker(ByteTrackTracker):
    name = "botsort"
    description = "BoT-SORT: ByteTrack + camera-motion compensation + appearance re-identification."

    def reset(self) -> None:
        super().reset()
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self.last_warp = np.eye(2, 3)

    # --- camera motion compensation (sparse optical flow + partial affine RANSAC) ---------
    def _estimate_camera_motion(self, frame: np.ndarray) -> np.ndarray:
        scale = 0.5 if max(frame.shape[:2]) > 720 else 1.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        warp = np.eye(2, 3)
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape and self._prev_pts is not None \
                and len(self._prev_pts) >= 8:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, self._prev_pts, None)
            if nxt is not None:
                good = status.reshape(-1) == 1
                if good.sum() >= 8:
                    m, _ = cv2.estimateAffinePartial2D(self._prev_pts[good], nxt[good], method=cv2.RANSAC)
                    if m is not None:
                        warp = m.copy()
                        warp[:, 2] /= scale
        self._prev_gray = gray
        self._prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=8, blockSize=3)
        return warp

    def _before_association(self, frame: np.ndarray | None, tracks: list[Track]) -> None:
        if frame is None or not self.config.use_gmc:
            return
        warp = self._estimate_camera_motion(frame)
        self.last_warp = warp
        R = warp[:, :2]
        t = warp[:, 2]
        if np.allclose(warp, np.eye(2, 3), atol=1e-3):
            return
        R8 = np.kron(np.eye(4), R)
        for tr in tracks:
            mean = R8 @ tr.mean
            mean[:2] += t
            tr.mean = mean
            tr.cov = R8 @ tr.cov @ R8.T

    # --- appearance -------------------------------------------------------------------------
    @staticmethod
    def embed(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        crop = frame[y1:y2, x1:x2]
        # ignore a border so background bleeding into the box matters less
        ch, cw = crop.shape[:2]
        crop = crop[ch // 10: ch - ch // 10 or ch, cw // 10: cw - cw // 10 or cw]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        n = np.linalg.norm(hist)
        return hist / n if n > 0 else None

    def _det_features(self, frame: np.ndarray | None, boxes: np.ndarray) -> list[np.ndarray | None]:
        if frame is None or not self.config.use_appearance:
            return [None] * len(boxes)
        return [self.embed(frame, b) for b in boxes]

    def _cost(self, tracks: list[Track], boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray,
              feats: list[np.ndarray | None], fuse: bool) -> np.ndarray:
        cost = super()._cost(tracks, boxes, scores, cls, feats, fuse)
        if cost.size == 0 or not self.config.use_appearance:
            return cost
        iou_cost = 1.0 - iou_matrix(np.array([t.box for t in tracks]), boxes)
        emb = np.ones_like(cost)
        for i, tr in enumerate(tracks):
            if tr.feature is None:
                continue
            for j, f in enumerate(feats):
                if f is not None:
                    emb[i, j] = (1.0 - float(np.dot(tr.feature, f))) / 2.0
        emb[emb > self.config.appearance_thresh] = 1.0
        emb[iou_cost > self.config.proximity_thresh] = 1.0
        fused = np.minimum(cost, emb)
        if self.config.class_aware:
            fused = _class_gate(fused, np.array([t.class_id for t in tracks]), cls, self.config.class_penalty)
        return fused


class SORTTracker(BaseTracker):
    name = "sort"
    description = "SORT: single-stage Kalman filter + Hungarian IoU association (classic baseline)."

    def reset(self) -> None:
        super().reset()
        self.kf = KalmanBoxFilter()

    def _update(self, dets: Detections, frame: np.ndarray | None) -> None:
        cfg = self.config
        keep = np.nonzero(dets.confidence >= cfg.high_thresh)[0]
        boxes = dets.xyxy[keep].astype(np.float64)
        scores = dets.confidence[keep]
        cls = dets.class_id[keep]
        labels = [dets.labels[i] for i in keep]
        for t in self.tracks:
            t.predict()
        cost = 1.0 - iou_matrix(np.array([t.box for t in self.tracks]).reshape(-1, 4), boxes)
        if cfg.class_aware:
            cost = _class_gate(cost, np.array([t.class_id for t in self.tracks]), cls, cfg.class_penalty)
        matches, u_t, u_d = linear_assignment(cost, 0.7)
        for ti, di in matches:
            self.tracks[ti].update(boxes[di], scores[di], int(cls[di]), labels[di], self.frame_idx, self._t, cfg.min_hits)
        for ti in u_t:
            tr = self.tracks[ti]
            if tr.state == TrackState.TENTATIVE:
                tr.mark_removed()
            else:
                tr.mark_lost()
        for di in u_d:
            self._spawn(boxes[di], scores[di], int(cls[di]), labels[di], self.kf)


class CentroidTracker(BaseTracker):
    name = "centroid"
    description = "Centroid: nearest-centre matching without a motion model (simple custom baseline)."

    def reset(self) -> None:
        super().reset()
        self.motion = StaticBoxModel()

    def _update(self, dets: Detections, frame: np.ndarray | None) -> None:
        cfg = self.config
        keep = np.nonzero(dets.confidence >= cfg.high_thresh)[0]
        boxes = dets.xyxy[keep].astype(np.float64)
        scores = dets.confidence[keep]
        cls = dets.class_id[keep]
        labels = [dets.labels[i] for i in keep]
        for t in self.tracks:
            t.predict()
        dist = centroid_distance(np.array([t.box for t in self.tracks]).reshape(-1, 4), boxes)
        cost = dist / max(cfg.max_centroid_distance, 1e-6)
        if cfg.class_aware:
            cost = _class_gate(cost, np.array([t.class_id for t in self.tracks]), cls, cfg.class_penalty)
        matches, u_t, u_d = linear_assignment(cost, 1.0)
        for ti, di in matches:
            self.tracks[ti].update(boxes[di], scores[di], int(cls[di]), labels[di], self.frame_idx, self._t, cfg.min_hits)
        for ti in u_t:
            tr = self.tracks[ti]
            if tr.state == TrackState.TENTATIVE:
                tr.mark_removed()
            else:
                tr.mark_lost()
        for di in u_d:
            self._spawn(boxes[di], scores[di], int(cls[di]), labels[di], self.motion)
