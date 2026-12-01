import json
from threading import Event
from types import SimpleNamespace

import av
import numpy as np
import pytest

from visionlab.inference.pipeline import FrameResult
from visionlab.inference.recording import LiveRecorder
from visionlab.inference.sources import Frame, FrameSource
from visionlab.models.base import Detections
from visionlab.models.manager import ModelSpec
from visionlab.tracking.base import TrackOutput, TrackState
from visionlab.ui import media_worker
from visionlab.ui.widgets import numpy_to_qimage


def test_live_recording_uses_capture_times_and_flushes_before_return(tmp_path):
    path = tmp_path / "compare.mp4"
    recorder = LiveRecorder(str(path))
    image = np.full((63, 65, 3), (20, 75, 180), dtype=np.uint8)
    comparison = np.full((63, 65, 3), (155, 110, 32), dtype=np.uint8)
    for timestamp in [300.0, 300.08, 300.23]:
        recorder.submit(image, comparison, timestamp)
    recorder.close()
    assert recorder.frames_written == 3
    assert recorder.recorded_fps == pytest.approx(2 / .23)
    with av.open(str(path)) as recording:
        frames = list(recording.decode(video=0))
        assert [float(f.pts * f.time_base) for f in frames] == pytest.approx([0, .08, .23], abs=.001)
        assert [(f.width, f.height) for f in frames] == [(130, 64)] * 3
        decoded = frames[-1].to_ndarray(format="bgr24")
        assert decoded[32, 32] == pytest.approx((20, 75, 180), abs=6)
        assert decoded[32, 96] == pytest.approx((155, 110, 32), abs=6)


def test_slow_encoder_does_not_block_the_live_loop(tmp_path, monkeypatch):
    release = Event()
    recorder = LiveRecorder(str(tmp_path / "unused.mp4"))
    timestamps = []

    def encode(main, compare, timestamp):
        assert release.wait(3)
        timestamps.append(timestamp)

    monkeypatch.setattr(recorder, "_encode", encode)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    try:
        for i in range(10):
            recorder.submit(image, None, i)
        assert recorder.skipped == 7
    finally:
        release.set()
        recorder.close()
    assert timestamps == [0, 1, 2]


def test_preview_owns_pixels_and_preserves_bgr_for_strided_crops():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    image[2, 6] = (15, 127, 244)
    preview = numpy_to_qimage(image[:, ::2])
    image[:] = 0
    assert preview.pixelColor(3, 2).getRgb() == (244, 127, 15, 255)


def test_tracking_annotations_only_draw_observed_tracks():
    image = np.zeros((180, 260, 3), dtype=np.uint8)
    detections = Detections.from_arrays([[140, 90, 190, 140]], [.48], [0], ["enemy"])
    observed = TrackOutput(1, np.array([20, 90, 70, 140]), .75, 0, "enemy",
                           TrackState.CONFIRMED, (300, 0), 3, True)
    predicted = TrackOutput(2, np.array([205, 90, 245, 140]), .75, 0, "enemy",
                            TrackState.LOST, (0, 0), 3, False)
    result = FrameResult(0, 0, detections, tracks=[observed, predicted], image_size=(260, 180))
    pipe = SimpleNamespace(tracker=SimpleNamespace(tracks=[]), adapter=SimpleNamespace(info=SimpleNamespace(name="Test")))
    cfg = media_worker.RunConfig(ModelSpec("yolo26"), tracker="bytetrack")
    worker = media_worker.MediaWorker(media_worker.SourceSpec("video"), cfg)

    annotated = worker._render(image, result, pipe, 30)

    assert annotated[90:145, 15:75].any()
    assert not annotated[110:120, 95:120].any()
    assert not annotated[65:, 135:].any()
    assert len(result.detections) == 1


@pytest.mark.parametrize("is_live", [True, False])
@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.parametrize("preview_visible", [True, False])
def test_recording_mode_preserves_expected_pixels_and_comparison(
    qapp, tmp_path, monkeypatch, is_live, clean, preview_visible,
):
    image = np.full((64, 64, 3), 45, dtype=np.uint8)

    class Source(FrameSource):
        def read(self):
            return next(frames, None)

    source = Source()
    source.is_live = is_live
    frames = iter([Frame(image, 0, 0), Frame(image, 1, .08)])
    monkeypatch.setattr(media_worker, "open_source", lambda *_args: source)
    spec = ModelSpec("yolo26")
    out = tmp_path / "recording.mp4"
    cfg = media_worker.RunConfig(spec, spec2=spec, record_path=str(out), record_clean=clean,
                                 preview_visible=preview_visible)
    worker = media_worker.MediaWorker(media_worker.SourceSpec("screen" if is_live else "video"), cfg)
    adapter = SimpleNamespace(class_names=[], backend=lambda: "test")
    pipe = SimpleNamespace(adapter=adapter, tracker=None,
                           process=lambda _, i, t: FrameResult(i, t, Detections.empty(), image_size=(64, 64)))
    monkeypatch.setattr(worker, "_make_pipeline", lambda *_args, **_kwargs: pipe)
    rendered = []

    def render(img, *_args):
        rendered.append(True)
        return np.full_like(img, 190)

    monkeypatch.setattr(worker, "_render", render)
    errors = []
    worker.failed.connect(lambda msg, _trace: errors.append(msg))
    worker.run()

    assert not errors
    assert bool(rendered) == (preview_visible or not is_live or not clean)
    if is_live:
        assert (worker.take_live_frame()["main"] is not None) == preview_visible
    with av.open(str(out)) as recording:
        decoded = list(recording.decode(video=0))
    assert len(decoded) == 2
    assert (decoded[0].width, decoded[0].height) == (64 if clean else 128, 64)
    assert decoded[0].to_ndarray(format="bgr24").mean() == pytest.approx(45 if clean else 190, abs=6)
    if is_live:
        assert decoded[1].time == pytest.approx(.08, abs=.001)
        profile = json.loads(out.with_suffix(".performance.json").read_text(encoding="utf-8"))
        assert profile["record_mode"] == ("clean" if clean else "annotated")
        assert profile["dimensions"] == [64, 64]
        assert profile["processed_frames"] == profile["encoded_frames"] == 2
        assert profile["recorded_fps"] == pytest.approx(12.5)
