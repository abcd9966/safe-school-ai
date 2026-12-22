from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.storage.db import create_session_factory
from safeschool.storage.event_writer import AsyncEventWriter
from safeschool.storage.repository import Repository


def _event(event_id: int) -> Event:
    return Event(
        id=event_id,
        event_type=EventType.FALL,
        severity=Severity.WARNING,
        status=EventStatus.NEW,
        score=0.9,
        camera_id="bahce_1",
        track_ids=(1,),
        started_at=0.0,
        last_seen_at=0.0,
    )


def test_async_writer_persists_in_order_and_close_flushes(tmp_path: Path) -> None:
    repository = Repository(create_session_factory(str(tmp_path / "w.db")))
    writer = AsyncEventWriter(repository, tmp_path, max_queue=4)
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    for i in range(1, 6):
        writer.submit(image, _event(i), created_at=float(i))
    writer.close()

    records = repository.list_events_with_id_greater_than(0)
    assert [r.created_at for r in records] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(Path(r.snapshot_path).exists() for r in records)


def test_slow_disk_does_not_block_submit(tmp_path: Path) -> None:
    repository = Repository(create_session_factory(str(tmp_path / "w.db")))
    release = threading.Event()

    def slow_save(snapshot_dir: Path, image: np.ndarray, event: Event) -> str:
        release.wait(timeout=5)
        return str(snapshot_dir / f"{event.id}.jpg")

    writer = AsyncEventWriter(repository, tmp_path, max_queue=4, save=slow_save)
    writer.submit(np.zeros((2, 2, 3), dtype=np.uint8), _event(1), created_at=1.0)
    # submit dondu; yazim hala bekliyor
    assert repository.list_events_with_id_greater_than(0) == []
    release.set()
    writer.close()
    assert len(repository.list_events_with_id_greater_than(0)) == 1


def test_submitted_image_is_copied(tmp_path: Path) -> None:
    repository = Repository(create_session_factory(str(tmp_path / "w.db")))
    seen: list[int] = []
    gate = threading.Event()

    def save(snapshot_dir: Path, image: np.ndarray, event: Event) -> str:
        gate.wait(timeout=5)
        seen.append(int(image[0, 0, 0]))
        return "x.jpg"

    writer = AsyncEventWriter(repository, tmp_path, max_queue=2, save=save)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    writer.submit(image, _event(1), created_at=1.0)
    image[:] = 255  # ana dongu kareyi sonradan degistirse bile
    gate.set()
    writer.close()
    assert seen == [0]


def test_snapshot_names_do_not_collide_across_sessions(tmp_path: Path) -> None:
    """Her oturumda Event.id 1'den baslar; ayni id eski goruntunun uzerine yazmamali."""
    from safeschool.storage.event_writer import save_snapshot

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    first = save_snapshot(tmp_path, image, _event(1))
    second = save_snapshot(tmp_path, image, _event(1))
    assert first != second
    assert Path(first).exists() and Path(second).exists()


def test_pipeline_restores_open_trackless_events_from_db(tmp_path: Path) -> None:
    import time

    from safeschool.config import load_config
    from safeschool.pipeline import build_alert_manager, restore_alert_state

    config = load_config("configs/default.yaml")
    repository = Repository(create_session_factory(str(tmp_path / "r.db")))
    now = time.time()
    trackless = Event(
        id=1, event_type=EventType.SMOKE_FIRE, severity=Severity.CRITICAL,
        status=EventStatus.NEW, score=0.9, camera_id="bahce_1", track_ids=(),
        started_at=now - 5, last_seen_at=now - 5,
    )
    repository.create_event(trackless, None, created_at=now - 5)
    repository.create_event(_event(2), None, created_at=now - 5)  # track'li -> atlanir

    manager = build_alert_manager(config)
    assert restore_alert_state(manager, repository, "bahce_1", config, now=now) == 1


def test_snapshot_dir_is_created_and_failed_write_keeps_event(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Eksik klasor olusturulur; goruntu yazilamazsa olay yine kaydedilir
    (snapshot_path bos kalir, var olmayan dosyaya isaret etmez)."""
    from safeschool.storage import event_writer
    from safeschool.storage.event_writer import SyncEventWriter, save_snapshot

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    nested = tmp_path / "yok" / "alt"
    path = save_snapshot(nested, image, _event(1))
    assert path is not None and Path(path).is_file()

    monkeypatch.setattr(event_writer.cv2, "imwrite", lambda *_a, **_k: False)
    repository = Repository(create_session_factory(str(tmp_path / "e.db")))
    SyncEventWriter(repository, nested).submit(image, _event(2), created_at=1.0)
    stored = repository.list_events()
    assert len(stored) == 1 and stored[0].snapshot_path is None
