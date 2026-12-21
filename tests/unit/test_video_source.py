from __future__ import annotations

import time

import numpy as np
import pytest

from safeschool.ingest import video_source as vs_module
from safeschool.ingest.video_source import VideoSource


class FakeCapture:
    """cv2.VideoCapture'in test icin sahte, kontrol edilebilir karsiligi."""

    def __init__(
        self, read_results: list[tuple[bool, np.ndarray | None]], opened: bool = True
    ) -> None:
        self._read_results = iter(read_results)
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - cv2 API ile uyum
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            return next(self._read_results)
        except StopIteration:
            return False, None

    def release(self) -> None:
        self.released = True


def _frame(value: int) -> np.ndarray:
    return np.full((2, 2, 3), value, dtype=np.uint8)


def test_rejects_non_positive_max_fps() -> None:
    with pytest.raises(ValueError):
        VideoSource("ornek.mp4", max_fps=0)


def test_file_source_reads_frames_then_ends_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture([(True, _frame(1)), (True, _frame(2)), (False, None)])
    monkeypatch.setattr(vs_module.cv2, "VideoCapture", lambda uri: capture)

    source = VideoSource("ornek.mp4", max_fps=1000)
    source.start()
    try:
        first = source.read(timeout=2.0)
        second = source.read(timeout=2.0)
        assert first is not None
        assert second is not None
        assert first.index == 0
        assert second.index == 1

        deadline = time.monotonic() + 2.0
        while not source.ended and time.monotonic() < deadline:
            time.sleep(0.01)
        assert source.ended
    finally:
        source.stop()

    assert capture.released


def test_max_fps_throttles_frame_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    results = [(True, _frame(i)) for i in range(5)] + [(False, None)]
    capture = FakeCapture(results)
    monkeypatch.setattr(vs_module.cv2, "VideoCapture", lambda uri: capture)

    source = VideoSource("ornek.mp4", max_fps=20)  # ~0.05s araliik hedeflenir
    source.start()
    try:
        first = source.read(timeout=2.0)
        second = source.read(timeout=2.0)
        assert first is not None
        assert second is not None
        assert second.timestamp - first.timestamp >= 0.03
    finally:
        source.stop()


def test_live_source_reconnects_after_read_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vs_module, "_RECONNECT_DELAYS_S", (0.01,))

    first_capture = FakeCapture([(False, None)])
    second_capture = FakeCapture([(True, _frame(9)), (False, None)])
    captures = iter([first_capture, second_capture])
    monkeypatch.setattr(vs_module.cv2, "VideoCapture", lambda uri: next(captures))

    source = VideoSource(0, max_fps=1000)  # int webcam index -> canli kaynak
    source.start()
    try:
        frame = source.read(timeout=2.0)
        assert frame is not None
        assert frame.image[0, 0, 0] == 9
    finally:
        source.stop()

    assert first_capture.released


def test_double_start_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture([(False, None)])
    monkeypatch.setattr(vs_module.cv2, "VideoCapture", lambda uri: capture)

    source = VideoSource("ornek.mp4", max_fps=1000)
    source.start()
    try:
        with pytest.raises(RuntimeError):
            source.start()
    finally:
        source.stop()


@pytest.mark.parametrize(
    ("uri", "expected_is_file"),
    [
        (0, False),
        ("rtsp://kamera/akis", False),
        ("http://192.168.1.10:8080/stream", False),
        ("HTTPS://kamera/mjpeg", False),
        ("rtmp://sunucu/canli", False),
        ("udp://@:1234", False),
        ("data/samples/fall.mp4", True),
    ],
)
def test_is_file_uri_classifies_live_streams(uri: str | int, expected_is_file: bool) -> None:
    from safeschool.ingest.video_source import _is_file_uri

    assert _is_file_uri(uri) is expected_is_file


class FakeTimedCapture(FakeCapture):
    """PTS (CAP_PROP_POS_MSEC) bildiren sahte dosya kaynagi."""

    def __init__(self, count: int, fps: float) -> None:
        super().__init__([(True, _frame(i)) for i in range(count)] + [(False, None)])
        self._fps = fps
        self._decoded = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        result = super().read()
        if result[0]:
            self._decoded += 1
        return result

    def get(self, prop: int) -> float:
        if prop == vs_module.cv2.CAP_PROP_POS_MSEC:
            return (self._decoded - 1) * 1000.0 / self._fps
        if prop == vs_module.cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0


def _drain(source: VideoSource) -> list:
    frames = []
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        frame = source.read(timeout=0.2)
        if frame is not None:
            frames.append(frame)
        elif source.ended:
            break
    return frames


def test_file_source_uses_video_time_and_samples_to_max_fps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeTimedCapture(count=30, fps=30.0)
    monkeypatch.setattr(vs_module.cv2, "VideoCapture", lambda uri: capture)

    source = VideoSource("ornek.mp4", max_fps=15, realtime=False)
    source.start()
    try:
        frames = _drain(source)
    finally:
        source.stop()

    # 30 FPS'lik 1 saniyelik video, 15 FPS'e orneklenir (her ikinci kare).
    assert len(frames) == 15
    assert [f.index for f in frames] == list(range(15))
    media = [f.media_time_s for f in frames]
    assert media[0] == pytest.approx(0.0)
    assert media[1] == pytest.approx(2 / 30)
    # Analiz saati isleme hizindan bagimsiz: video zamani kadar ilerler.
    assert frames[-1].timestamp - frames[0].timestamp == pytest.approx(28 / 30)
    assert all(f.captured_monotonic is not None and f.captured_wall is not None for f in frames)


def test_file_source_does_not_drop_frames_for_slow_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeTimedCapture(count=6, fps=10.0)
    monkeypatch.setattr(vs_module.cv2, "VideoCapture", lambda uri: capture)

    source = VideoSource("ornek.mp4", max_fps=1000, realtime=False)
    source.start()
    try:
        time.sleep(0.2)  # tuketici geride kalir; dosyada kare atlanmamali
        frames = _drain(source)
    finally:
        source.stop()

    assert [f.index for f in frames] == list(range(6))
    assert source.dropped_frames == 0


def test_live_source_timestamp_is_monotonic_anchored_to_wall_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeCapture([(True, _frame(i)) for i in range(3)])
    monkeypatch.setattr(vs_module.cv2, "VideoCapture", lambda uri: capture)
    # Duvar saati geri alinsa bile analiz saati geri gitmemeli.
    wall = iter([1_000_000.0] + [10.0] * 100)
    monkeypatch.setattr(vs_module.time, "time", lambda: next(wall))

    source = VideoSource(0, max_fps=1000)
    source.start()
    try:
        first = source.read(timeout=2.0)
        second = source.read(timeout=2.0)
    finally:
        source.stop()

    assert first is not None and second is not None
    assert first.media_time_s is None
    assert first.timestamp >= 1_000_000.0
    assert second.timestamp >= first.timestamp
