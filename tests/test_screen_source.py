import threading

import mss
import numpy as np
import pytest

from visionlab.inference.sources import ScreenSource, capture_clock


def test_screen_capture_prefetches_one_frame_and_discards_paused_buffer(monkeypatch):
    class Capture:
        def __enter__(self):
            self.owner = threading.get_ident()
            self.count = 0
            return self

        def __exit__(self, *_):
            assert threading.get_ident() == self.owner

        def grab(self, _box):
            assert threading.get_ident() == self.owner
            self.count += 1
            return np.full((6, 8, 4), self.count, np.uint8)

    monkeypatch.setattr(mss, "mss", Capture)
    with ScreenSource(region=(0, 0, 8, 6), max_fps=120) as source:
        assert source.image_size == (8, 6)
        assert source._latest is None
        before_capture = capture_clock()
        first = source.read()
        assert before_capture <= first.captured_at <= capture_clock()
        assert first.index == 0
        assert first.image[0, 0, 0] == 1
        with source._condition:
            assert source._condition.wait_for(lambda: source._latest is not None, timeout=2)
            assert source._latest[0][0, 0, 0] == 2
        source.set_paused(True)
        with source._condition:
            assert source._latest is None
        second = source.read()
        assert second.index == 1
        assert second.timestamp > first.timestamp
        assert second.image[0, 0, 0] == 3
    assert source.read() is None


def test_screen_capture_reports_startup_error(monkeypatch):
    def fail():
        raise OSError("capture unavailable")

    monkeypatch.setattr(mss, "mss", fail)
    with ScreenSource() as source, pytest.raises(OSError, match="capture unavailable"):
        source.read()


@pytest.mark.parametrize("unavailable", ["idle", "error", "size changed"])
def test_monitor_capture_falls_back_to_mss_when_duplication_stops(monkeypatch, unavailable):
    from visionlab.inference import sources

    box = {"left": 0, "top": 0, "width": 8, "height": 6}
    releases = []

    class Duplication:
        def __init__(self):
            self.owner = threading.get_ident()
            self.count = 0

        def grab(self):
            assert threading.get_ident() == self.owner
            self.count += 1
            if self.count == 1:
                return np.full((6, 8, 3), 19, np.uint8)
            if unavailable == "error":
                raise OSError("desktop is unavailable")
            if unavailable == "size changed":
                return np.zeros((4, 4, 3), np.uint8)
            return None

        def release(self):
            assert threading.get_ident() == self.owner
            releases.append(True)

    class Capture:
        monitors = [box, box]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, requested):
            assert requested == box
            return np.full((6, 8, 4), 35, np.uint8)

    monkeypatch.setattr(mss, "mss", Capture)
    monkeypatch.setattr(sources, "_open_desktop_duplication", lambda _: Duplication())
    with ScreenSource(max_fps=144) as source:
        assert source.fps == 144
        assert source.image_size == (8, 6)
        first = source.read()
        assert source.capture_backend == "DXGI"
        assert first.image[0, 0, 0] == 19
        second = source.read()
        assert source.capture_backend == "MSS"
        assert second.image[0, 0, 0] == 35
        assert second.timestamp > first.timestamp
    assert releases == [True]
