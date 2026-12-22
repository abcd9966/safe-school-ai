"""FrameBroadcaster birim testleri (ag gerektirmez)."""

from __future__ import annotations

import threading

from safeschool.api.mjpeg_stream import FrameBroadcaster


def test_latest_none_before_any_frame() -> None:
    bc = FrameBroadcaster()
    assert bc.latest() is None


def test_update_sets_latest_and_bumps_seq() -> None:
    bc = FrameBroadcaster()
    bc.update(b"frame-1")
    assert bc.latest() == b"frame-1"
    seq1, frame1 = bc.wait_for_next(last_seq=0, timeout=0.1)
    assert seq1 == 1
    assert frame1 == b"frame-1"


def test_wait_for_next_returns_immediately_when_newer_exists() -> None:
    bc = FrameBroadcaster()
    bc.update(b"a")
    bc.update(b"b")
    # Istemci seq=1'deydi; seq=2 zaten mevcut -> beklemeden doner
    seq, frame = bc.wait_for_next(last_seq=1, timeout=0.1)
    assert seq == 2
    assert frame == b"b"


def test_wait_for_next_blocks_until_update() -> None:
    bc = FrameBroadcaster()
    bc.update(b"first")
    results: list[tuple[int, bytes | None]] = []

    def waiter() -> None:
        results.append(bc.wait_for_next(last_seq=1, timeout=2.0))

    thread = threading.Thread(target=waiter)
    thread.start()
    bc.update(b"second")
    thread.join(timeout=2.0)

    assert results == [(2, b"second")]


def test_hub_serves_each_camera_separately() -> None:
    import httpx

    from safeschool.api.mjpeg_stream import BroadcasterHub, start_mjpeg_server

    hub = BroadcasterHub()
    hub.get("bahce_1").update(b"jpeg-bahce")
    hub.get("giris").update(b"jpeg-giris")
    server = start_mjpeg_server(hub, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert httpx.get(f"{base}/cameras").json() == ["bahce_1", "giris"]
        assert httpx.get(f"{base}/snapshot/giris").content == b"jpeg-giris"
        assert httpx.get(f"{base}/snapshot/bahce_1").content == b"jpeg-bahce"
        assert httpx.get(f"{base}/snapshot").content == b"jpeg-bahce"  # varsayilan: ilk kamera
        assert httpx.get(f"{base}/snapshot/yok").status_code == 404
        assert httpx.get(f"{base}/stream/yok").status_code == 404
    finally:
        server.shutdown()
        server.server_close()
