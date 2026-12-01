from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from scripts.resume_training import acquire_lock, release_lock


def test_acquire_lock_succeeds_when_no_lock_exists(tmp_path: Path) -> None:
    lock_path = tmp_path / "training.lock"
    assert acquire_lock(lock_path) is True
    assert lock_path.exists()
    assert lock_path.read_text(encoding="utf-8").strip() == str(os.getpid())


def test_acquire_lock_fails_when_another_live_process_holds_it(tmp_path: Path) -> None:
    lock_path = tmp_path / "training.lock"
    # gercek olmayan ama "canli" varsayilacak pid
    lock_path.write_text("99999999", encoding="utf-8")

    with patch("scripts.resume_training._pid_is_alive", return_value=True):
        assert acquire_lock(lock_path) is False
    # Kilit dosyasi baskasina ait oldugu icin dokunulmamali.
    assert lock_path.read_text(encoding="utf-8").strip() == "99999999"


def test_acquire_lock_cleans_up_stale_lock_from_dead_process(tmp_path: Path) -> None:
    lock_path = tmp_path / "training.lock"
    lock_path.write_text("12345", encoding="utf-8")

    with patch("scripts.resume_training._pid_is_alive", return_value=False):
        assert acquire_lock(lock_path) is True
    assert lock_path.read_text(encoding="utf-8").strip() == str(os.getpid())


def test_acquire_lock_handles_malformed_lock_file(tmp_path: Path) -> None:
    lock_path = tmp_path / "training.lock"
    lock_path.write_text("not-a-pid", encoding="utf-8")

    assert acquire_lock(lock_path) is True
    assert lock_path.read_text(encoding="utf-8").strip() == str(os.getpid())


def test_release_lock_removes_file(tmp_path: Path) -> None:
    lock_path = tmp_path / "training.lock"
    lock_path.write_text(str(os.getpid()), encoding="utf-8")
    release_lock(lock_path)
    assert not lock_path.exists()


def test_release_lock_is_safe_when_file_already_gone(tmp_path: Path) -> None:
    lock_path = tmp_path / "training.lock"
    release_lock(lock_path)  # hic var olmadi, hata vermemeli
    assert not lock_path.exists()
