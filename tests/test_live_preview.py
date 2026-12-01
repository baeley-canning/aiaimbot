from types import SimpleNamespace

from visionlab.models.manager import ModelSpec
from visionlab.ui.media_worker import MediaWorker, RunConfig, SourceSpec


def test_slow_preview_consumes_latest_completed_live_frame():
    worker = MediaWorker(SourceSpec("screen"), RunConfig(ModelSpec("yolo26")))
    notifications = []
    worker.live_frame_ready.connect(lambda: notifications.append(True))
    for index in range(100):
        worker.publish_live_frame({"index": index})
    assert len(notifications) == 1
    assert worker.take_live_frame() == {"index": 99}
    worker.publish_live_frame({"index": 100})
    assert len(notifications) == 2
    assert worker.take_live_frame() == {"index": 100}


def test_live_preview_limits_cost_without_disabling_updates():
    worker = MediaWorker(SourceSpec("screen"), RunConfig(ModelSpec("yolo26")))
    source = SimpleNamespace(is_live=True)
    assert worker._show_preview(source, 0, .04)
    worker._last_preview_at = .04
    worker._preview_cost = .014
    assert not worker._show_preview(source, .04, .072)
    assert worker._show_preview(source, .075, .105)
    assert worker._show_preview(source, .05, .06)
    worker.pause(True)
    assert worker._show_preview(source, .04, .072)
