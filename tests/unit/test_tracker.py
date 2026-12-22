"""PoseTracker: paylasilan poz modeli + kamera basina ByteTrack.

Gercek Ultralytics `Results` nesneleri ve gercek BYTETracker kullanilir;
yalnizca model ciktisi sahtedir (agirlik veya GPU gerekmez).
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from safeschool.vision import inference as inference_module
from safeschool.vision.inference import BatchingPredictor, ModelRegistry, precision_kwargs
from safeschool.vision.tracker import PoseTracker


def _pose_result(image: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> Results:
    n = len(boxes)
    data = torch.zeros((n, 6), dtype=torch.float32)
    keypoints = torch.zeros((n, 17, 3), dtype=torch.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        data[i] = torch.tensor([x1, y1, x2, y2, 0.9, 0.0])
        keypoints[i, :, 0] = (x1 + x2) / 2
        keypoints[i, :, 1] = torch.linspace(y1, y2, 17)
        keypoints[i, :, 2] = 0.9
    return Results(image, path="frame", names={0: "person"}, boxes=data, keypoints=keypoints)


class _ScriptedPredictor:
    """Her cagrida sirayla verilen kutulari tespit eden sahte model."""

    def __init__(self, script: list[list[tuple[float, float, float, float]]]) -> None:
        self._script = script
        self.calls = 0

    def predict_one(self, image: np.ndarray) -> Results:
        boxes = self._script[min(self.calls, len(self._script) - 1)]
        self.calls += 1
        return _pose_result(image, boxes)


def _walk(start_x: float, frames: int) -> list[list[tuple[float, float, float, float]]]:
    return [[(start_x + 2 * i, 50.0, start_x + 40 + 2 * i, 150.0)] for i in range(frames)]


def test_track_ids_persist_across_frames() -> None:
    tracker = PoseTracker(predictor=_ScriptedPredictor(_walk(100.0, 6)))
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    ids = [
        [o.track_id for o in tracker.track(image, timestamp=i / 15, frame_index=i)]
        for i in range(6)
    ]
    assert ids[0] == [1]
    assert all(frame_ids == [1] for frame_ids in ids)


def test_two_cameras_sharing_one_model_keep_separate_track_state() -> None:
    """Ayni poz modeli iki kameraya hizmet eder; ID uzaylari birbirini etkilemez."""
    shared_script = _walk(100.0, 10)
    predictor = _ScriptedPredictor(shared_script)
    camera_a = PoseTracker(predictor=predictor)
    camera_b = PoseTracker(predictor=predictor)
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(4):
        a = camera_a.track(image, timestamp=i / 15, frame_index=i)
        b = camera_b.track(image, timestamp=i / 15, frame_index=i)
    assert [o.track_id for o in a] == [1]
    assert [o.track_id for o in b] == [1]  # B'nin ilk kisisi de 1: ayri sayac


def test_reset_clears_tracking_state() -> None:
    tracker = PoseTracker(predictor=_ScriptedPredictor(_walk(100.0, 4)))
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    tracker.track(image, 0.0, 0)
    tracker.reset()
    assert tracker._tracker.tracked_stracks == []


def test_precision_kwargs_maps_half_to_installed_api() -> None:
    kwargs = precision_kwargs(True)
    assert kwargs in ({"quantize": 16}, {"half": True})
    assert precision_kwargs(False) in ({"quantize": None}, {"half": False})


class _BatchRecorder:
    weights = "fake.pt"
    conf = 0.5

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.release = threading.Event()

    def predict(self, images: list[np.ndarray]) -> list[int]:
        self.release.wait(timeout=2.0)
        self.batch_sizes.append(len(images))
        return [int(image[0, 0, 0]) for image in images]


def test_batching_predictor_groups_concurrent_cameras_and_routes_results() -> None:
    inner = _BatchRecorder()
    batcher = BatchingPredictor(inner, max_batch=4, max_wait_ms=200.0)  # type: ignore[arg-type]
    results: dict[int, int] = {}

    def camera(value: int) -> None:
        image = np.full((2, 2, 3), value, dtype=np.uint8)
        results[value] = batcher.predict_one(image)

    threads = [threading.Thread(target=camera, args=(v,)) for v in (1, 2, 3)]
    for t in threads:
        t.start()
    inner.release.set()
    for t in threads:
        t.join(timeout=5.0)
    batcher.close()

    assert results == {1: 1, 2: 2, 3: 3}  # her kamera kendi sonucunu alir
    assert sum(inner.batch_sizes) == 3
    assert max(inner.batch_sizes) > 1  # en az bir toplu gecis
    assert batcher.stats.frames == 3


def test_batching_predictor_propagates_errors() -> None:
    class _Failing:
        weights = "x.pt"
        conf = 0.5

        def predict(self, images: list[np.ndarray]) -> list[int]:
            raise RuntimeError("cuda hatasi")

    batcher = BatchingPredictor(_Failing(), max_batch=2, max_wait_ms=1.0)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="cuda hatasi"):
        batcher.predict_one(np.zeros((2, 2, 3), dtype=np.uint8))
    batcher.close()


class _FakeYOLO:
    instances = 0

    def __init__(self, weights: str) -> None:
        _FakeYOLO.instances += 1
        self.weights = weights


def test_model_registry_loads_each_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    _FakeYOLO.instances = 0
    registry = ModelRegistry(max_batch=4)
    first = registry.get("yolo11n-pose.pt", conf=0.4)
    second = registry.get("yolo11n-pose.pt", conf=0.4)
    other = registry.get("yolo11n.pt", conf=0.25)
    crops = registry.get("weapon.pt", conf=0.3, batched=False)
    assert first is second
    assert other is not first
    assert isinstance(first, BatchingPredictor)
    assert not isinstance(crops, BatchingPredictor)
    assert _FakeYOLO.instances == 3
    registry.close()


def test_single_camera_registry_has_no_batching_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    registry = ModelRegistry(max_batch=1)
    assert not isinstance(registry.get("yolo11n-pose.pt", conf=0.4), BatchingPredictor)
