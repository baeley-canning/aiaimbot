"""Background media processing shared by the Detection and Tracking studios.

Frames are read, run through one or two perception pipelines, rendered and handed to the UI as QImages - all
off the UI thread. Parameters (confidence, class filter, prompt...) can be changed live; changes take effect on
the next frame (or immediately re-run on the current still image).
"""
from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from visionlab.inference.crowded_frames import LIVE_INFERENCE_BUDGET
from visionlab.inference.pipeline import FrameResult, PerceptionPipeline
from visionlab.inference.recording import LiveRecorder
from visionlab.inference.render import draw_detections, draw_hud, draw_predictions, draw_tracks
from visionlab.inference.sources import FrameSource, ScreenSource, capture_clock, open_source
from visionlab.models.manager import ModelSpec, get_model_manager
from visionlab.tracking.metrics import tracking_stats
from visionlab.tracking.registry import create_tracker
from visionlab.ui.widgets import numpy_to_qimage

log = logging.getLogger(__name__)


@dataclass
class SourceSpec:
    kind: str  # image | images | folder | video | webcam | screen
    value: Any = None
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def is_still(self) -> bool:
        return self.kind == "image"


@dataclass
class RunConfig:
    spec: ModelSpec
    spec2: ModelSpec | None = None
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int | None = None
    prompt: str | None = None
    classes: set[str] | None = None
    tracker: str | None = None
    tracker_config: dict[str, Any] = field(default_factory=dict)
    predictor: str | None = None
    horizons: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0])
    record_path: str | None = None
    record_clean: bool = False
    preview_visible: bool = True
    realtime: bool = False
    palette: dict[str, str] = field(default_factory=dict)
    show_conf: bool = True
    collect_detections: bool = False  # keep per-frame detections (tracker comparison)


class MediaWorker(QObject):
    live_frame_ready = Signal()
    frame = Signal(object)    # dict: main (QImage), compare (QImage|None), stats, result, result2, index
    loaded = Signal(dict)
    status = Signal(str)
    tracking = Signal(dict)   # periodic tracking statistics
    finished = Signal(dict)
    failed = Signal(str, str)

    def __init__(self, source: SourceSpec, cfg: RunConfig) -> None:
        super().__init__()
        self.source_spec = source
        self.cfg = cfg
        self._lock = threading.Lock()
        self._latest_live_frame: dict[str, Any] | None = None
        self._stop = False
        self._paused = False
        self._step = False
        self._rerun = False
        self._settings_changed = False
        self._preview_visible = cfg.preview_visible
        self.history: deque[dict[str, Any]] = deque(maxlen=300)
        self.frames_processed = 0
        self.detail_passes = 0
        self.preview_frames = 0
        self._last_preview_at: float | None = None
        self._preview_cost = .006
        self.detections_log: list[Any] = []
        self.pipeline: PerceptionPipeline | None = None
        self.pipeline2: PerceptionPipeline | None = None

    # ------------------------------------------------------------------ controls (called from the UI thread)
    def stop(self) -> None:
        self._stop = True

    def publish_live_frame(self, payload: dict[str, Any]) -> None:
        with self._lock:
            notify = self._latest_live_frame is None
            self._latest_live_frame = payload
        if notify:
            self.live_frame_ready.emit()

    def take_live_frame(self) -> dict[str, Any] | None:
        with self._lock:
            payload = self._latest_live_frame
            self._latest_live_frame = None
        return payload

    def pause(self, paused: bool) -> None:
        self._paused = paused

    def step(self) -> None:
        self._step = True

    def set_preview_visible(self, visible: bool) -> None:
        self._preview_visible = visible

    def update(self, **params: Any) -> None:
        with self._lock:
            for k, v in params.items():
                if self.frames_processed and getattr(self.cfg, k) != v:
                    self._settings_changed = True
                setattr(self.cfg, k, v)
            self._rerun = True

    # ------------------------------------------------------------------ worker
    def _make_pipeline(self, spec: ModelSpec, keep_others: bool) -> PerceptionPipeline:
        adapter = get_model_manager().acquire(spec, keep_others=keep_others)
        tracker_config = {"recover_weak_tracks": spec.recover_weak_tracks, **self.cfg.tracker_config}
        tracker = create_tracker(self.cfg.tracker, tracker_config) if self.cfg.tracker else None
        return PerceptionPipeline(adapter, conf=self.cfg.conf, iou=self.cfg.iou, imgsz=self.cfg.imgsz, prompt=self.cfg.prompt,
                                  classes=self.cfg.classes, tracker=tracker, predictor=self.cfg.predictor,
                                  horizons=self.cfg.horizons, refine_crowded_frames=spec.refine_crowded_frames)

    def _sync_params(self, pipe: PerceptionPipeline) -> None:
        with self._lock:
            pipe.conf, pipe.iou, pipe.imgsz = self.cfg.conf, self.cfg.iou, self.cfg.imgsz
            pipe.prompt, pipe.classes = self.cfg.prompt, self.cfg.classes

    def _show_preview(self, source: FrameSource, started_at: float, ready_to_render: float) -> bool:
        if not source.is_live:
            return True
        if not self._preview_visible:
            return False
        if self._paused or self._last_preview_at is None:
            return True
        return (ready_to_render - started_at + self._preview_cost <= .035
                or ready_to_render - self._last_preview_at >= .050)

    def _render(self, img: np.ndarray, res: FrameResult, pipe: PerceptionPipeline, fps: float) -> np.ndarray:
        out = img.copy()
        if pipe.tracker is not None:
            observed = [track for track in res.tracks if track.observed]
            draw_tracks(out, observed, show_velocity=False)
            if res.predictions:
                draw_predictions(out, res.predictions)
        else:
            draw_detections(out, res.detections, self.cfg.palette, self.cfg.show_conf)
        n = len(res.tracks) if pipe.tracker is not None else len(res.detections)
        draw_hud(out, [f"{pipe.adapter.info.name.split(' (')[0]} | {res.backend}",
                       f"{'tracks' if pipe.tracker else 'detections'}: {n} | inference {res.inference_ms:.1f} ms | {fps:.1f} FPS"])
        return out

    def _recording_profile(self, recorder: LiveRecorder) -> dict[str, Any]:
        samples = [s for s in self.history if s["index"] >= 8]
        span = samples[-1]["ready_at"] - samples[0]["ready_at"] if len(samples) >= 2 else 0
        stages = ("capture_wait_ms", "inference_ms", "tracking_ms", "preview_ms", "record_submit_ms", "frame_age_ms")
        timings = {}
        for stage in stages:
            values = [s[stage] for s in samples if s[stage] is not None]
            if stage == "inference_ms":
                values = [s[stage] + (s["inference_ms2"] or 0) for s in samples]
            if values:
                timings[stage] = np.round(np.percentile(values, (50, 95)), 2).tolist()
        if recorder.encode_ms:
            timings["encode_ms"] = np.round(np.percentile(list(recorder.encode_ms), (50, 95)), 2).tolist()
        screen_metadata = {}
        if self.source_spec.kind == "screen":
            screen_metadata = {
                "capture_fps_limit": self.source_spec.options.get("max_fps", 60.0),
                "capture_backends": dict(Counter(s["capture_backend"] for s in samples if "capture_backend" in s)),
            }
        return {
            "model": self.cfg.spec.display_name,
            "backend": self.history[-1]["backend"],
            "source": self.source_spec.kind,
            "dimensions": samples[-1]["dimensions"] if samples else self.history[-1]["dimensions"],
            "tracker": self.cfg.tracker,
            "tracker_settings": {"recover_weak_tracks": self.cfg.spec.recover_weak_tracks, **self.cfg.tracker_config},
            "confidence": self.cfg.conf,
            "input_size": self.cfg.imgsz or self.cfg.spec.imgsz,
            "settings_changed": self._settings_changed,
            "record_mode": "clean" if self.cfg.record_clean else "annotated",
            "processed_frames": self.frames_processed,
            "detail_passes": self.detail_passes,
            "preview_frames": self.preview_frames,
            "encoded_frames": recorder.frames_written,
            "skipped_encoder_frames": recorder.skipped,
            "profiled_frames": len(samples),
            "profiled_seconds": round(span, 3),
            "processing_fps": round((len(samples) - 1) / span, 2) if span else None,
            "recorded_fps": round(recorder.recorded_fps, 2) if recorder.recorded_fps is not None else None,
            "stage_ms_median_p95": timings,
            **screen_metadata,
        }

    @Slot()
    def run(self) -> None:
        source: FrameSource | None = None
        writer = None
        live_recorder = None
        recording_origin = None
        try:
            self.status.emit("loading model...")
            self.pipeline = self._make_pipeline(self.cfg.spec, keep_others=False)
            if self.cfg.spec2 is not None:
                self.pipeline2 = self._make_pipeline(self.cfg.spec2, keep_others=True)
            self.loaded.emit({
                "classes": self.pipeline.adapter.class_names, "backend": self.pipeline.adapter.backend(),
                "classes2": self.pipeline2.adapter.class_names if self.pipeline2 else None,
                "backend2": self.pipeline2.adapter.backend() if self.pipeline2 else None,
            })
            source = open_source(self.source_spec.kind, self.source_spec.value, **self.source_spec.options)
            for pipe in (self.pipeline, self.pipeline2):
                if pipe is not None and source.is_live:
                    pipe.inference_budget = LIVE_INFERENCE_BUDGET
            if isinstance(source, ScreenSource) and not self._stop:
                self.status.emit("warming up screen inference...")
                image_size = source.image_size
                for pipe in (self.pipeline, self.pipeline2):
                    if pipe is not None and not self._stop:
                        pipe.warmup(image_size=image_size)
            self.status.emit(f"running on {source.name}")
            fps_ema = 0.0
            last_frame = None
            last_t = time.perf_counter()
            frame_interval = 1.0 / max(1.0, source.fps)
            done_reading = False
            while not self._stop:
                rerun = False
                with self._lock:
                    if self._rerun:
                        rerun, self._rerun = True, False
                if (self._paused and not self._step and not rerun) or (done_reading and not rerun):
                    source.set_paused(True)
                    time.sleep(0.03)
                    continue
                read_started = time.perf_counter()
                if rerun and last_frame is not None and (self._paused or done_reading or self.source_spec.is_still):
                    frame = last_frame  # re-run the current still/paused frame with the new parameters
                else:
                    frame = source.read()
                    if frame is None:
                        done_reading = True
                        self.status.emit("end of source")
                        if not self.source_spec.is_still and self.source_spec.kind not in ("images", "folder"):
                            break
                        continue
                    last_frame = frame
                self._step = False
                t0 = time.perf_counter()
                self._sync_params(self.pipeline)
                if frame.captured_at is not None:
                    res = self.pipeline.process_frame(frame)
                else:
                    res = self.pipeline.process(frame.image, frame.index, frame.timestamp)
                self.detail_passes += int(res.detail_pass)
                res2 = None
                comp = None
                if self.pipeline2 is not None:
                    self._sync_params(self.pipeline2)
                    res2 = self.pipeline2.process(frame.image, frame.index, frame.timestamp)
                render_started = time.perf_counter()
                show_preview = self._show_preview(source, t0, render_started)
                main = None
                if show_preview or (self.cfg.record_path and not self.cfg.record_clean):
                    main = self._render(frame.image, res, self.pipeline, fps_ema)
                    if res2 is not None:
                        comp = self._render(frame.image, res2, self.pipeline2, fps_ema)
                record_started = time.perf_counter()
                if self.cfg.record_path and not self.source_spec.is_still:
                    recording_main = frame.image if self.cfg.record_clean else main
                    recording_compare = None if self.cfg.record_clean else comp
                    if source.is_live:
                        if live_recorder is None:
                            live_recorder = LiveRecorder(self.cfg.record_path)
                            recording_origin = frame.timestamp
                        live_recorder.submit(recording_main, recording_compare, frame.timestamp)
                    else:
                        canvas = (np.hstack((recording_main, recording_compare)) if recording_compare is not None
                                  else recording_main)
                        if writer is None:
                            h, w = canvas.shape[:2]
                            writer = cv2.VideoWriter(self.cfg.record_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                                     source.fps, (w, h))
                            if not writer.isOpened():
                                raise OSError(f"Could not open video recording: {self.cfg.record_path}")
                        writer.write(canvas)
                conversion_started = time.perf_counter()
                main_image = numpy_to_qimage(main) if show_preview and main is not None else None
                compare_image = numpy_to_qimage(comp) if show_preview and comp is not None else None
                ready_at = time.perf_counter()
                preview_seconds = (record_started - render_started) + (ready_at - conversion_started)
                if main_image is not None:
                    self.preview_frames += 1
                    self._last_preview_at = ready_at
                    self._preview_cost = .8 * self._preview_cost + .2 * preview_seconds
                if self.cfg.collect_detections:
                    self.detections_log.append((frame.index, frame.timestamp, res.detections))
                dt = time.perf_counter() - last_t
                last_t = time.perf_counter()
                inst = 1.0 / dt if dt > 0 else 0.0
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
                counts: dict[str, int] = {}
                for lb in res.detections.labels:
                    counts[lb] = counts.get(lb, 0) + 1
                stats = {"index": frame.index, "timestamp": frame.timestamp, "fps": fps_ema, "inference_ms": res.inference_ms,
                         "backend": res.backend,
                         "captured_at": frame.captured_at,
                         "recording_time": frame.timestamp - recording_origin if recording_origin is not None else None,
                         "total_ms": (time.perf_counter() - t0) * 1000, "detections": len(res.detections), "counts": counts,
                         "tracks": len(res.tracks), "source": frame.source_name,
                         "total_frames": source.total_frames, "detections2": len(res2.detections) if res2 else None,
                         "inference_ms2": res2.inference_ms if res2 else None,
                         "backend2": res2.backend if res2 else None}
                if live_recorder is not None:
                    inference_ms = res.inference_ms + (res2.inference_ms if res2 else 0)
                    stats.update(dimensions=list(res.image_size), ready_at=ready_at,
                                 capture_wait_ms=(t0 - read_started) * 1000,
                                 tracking_ms=max(0, (render_started - t0) * 1000 - inference_ms),
                                 preview_ms=preview_seconds * 1000,
                                 record_submit_ms=(conversion_started - record_started) * 1000,
                                 frame_age_ms=(capture_clock() - frame.captured_at) * 1000
                                 if frame.captured_at is not None else None)
                    if isinstance(source, ScreenSource):
                        stats["capture_backend"] = source.capture_backend
                self.history.append(stats)
                self.frames_processed += 1
                publish = self.publish_live_frame if source.is_live else self.frame.emit
                publish({"main": main_image, "compare": compare_image,
                                 "raw": frame.image if self.source_spec.is_still or self._paused else None,
                                 "annotated": main, "annotated_compare": comp,
                                 "stats": stats, "result": res, "result2": res2})
                if self.pipeline.tracker is not None and (frame.index % 10 == 0):
                    self.tracking.emit(self._tracking_snapshot())
                if self.cfg.realtime and not source.is_live:
                    spare = frame_interval - (time.perf_counter() - t0)
                    if spare > 0:
                        time.sleep(spare)
                if self.source_spec.kind in ("images", "folder") and not self.cfg.realtime:
                    time.sleep(0.0)
            summary: dict[str, Any] = {"frames": self.frames_processed}
            if live_recorder is not None:
                summary["recording_skipped"] = live_recorder.skipped
                recorder, live_recorder = live_recorder, None
                recorder.close()
                profile = self._recording_profile(recorder)
                summary["recording_fps"] = profile["recorded_fps"]
                profile_path = Path(recorder.path).with_suffix(".performance.json")
                try:
                    profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
                    summary["profile_path"] = str(profile_path)
                except OSError:
                    log.warning("Could not save recording performance profile", exc_info=True)
            if writer is not None:
                writer.release()
                writer = None
            if self.pipeline.tracker is not None:
                summary["tracking"] = self._tracking_snapshot()
                self.tracking.emit(summary["tracking"])
            self.finished.emit(summary)
        except Exception as exc:  # noqa: BLE001
            log.exception("media worker failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}", traceback.format_exc())
        finally:
            if live_recorder is not None:
                try:
                    live_recorder.close()
                except Exception:
                    log.exception("Failed to finalize live recording")
            if writer is not None:
                writer.release()
            if source is not None:
                source.close()

    def _tracking_snapshot(self) -> dict[str, Any]:
        tr = self.pipeline.tracker if self.pipeline else None
        if tr is None:
            return {}
        stats = tracking_stats(tr, self.frames_processed).to_dict()
        stats["live"] = [t.summary(tr.frame_dt) for t in tr.tracks if t.hits >= tr.config.min_hits]
        stats["trajectories"] = {t.id: t.trajectory() for t in tr.all_tracks()}
        stats["labels"] = {t.id: t.label for t in tr.all_tracks()}
        return stats
