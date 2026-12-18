from __future__ import annotations

from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from dashboard.app import _crop_from_snapshot

APP_PATH = str(Path(__file__).resolve().parents[2] / "dashboard" / "app.py")


def test_app_loads_on_default_page_without_api_running() -> None:
    """API'ye ulasilamasa bile sayfa comeden, API'ye baglanilamadi hatasiyla acilmali."""
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    assert not at.exception


def test_switching_to_each_page_does_not_crash() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    for page in ("Olaylar", "Metrikler", "Sistem", "Ayarlar", "Canlı"):
        at.sidebar.radio[0].set_value(page)
        at.run(timeout=15)
        assert not at.exception, f"{page} sayfasi hata verdi"


def _sample_png_bytes() -> bytes:
    import io

    image = Image.new("RGB", (100, 100), color=(10, 20, 30))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_crop_from_snapshot_with_valid_bounds() -> None:
    cropped = _crop_from_snapshot(
        _sample_png_bytes(), {"crop_x1": 10, "crop_y1": 10, "crop_x2": 50, "crop_y2": 40}
    )
    assert cropped is not None
    assert cropped.size == (40, 30)


def test_crop_from_snapshot_missing_bounds_returns_none() -> None:
    assert _crop_from_snapshot(_sample_png_bytes(), {}) is None


def test_crop_from_snapshot_non_numeric_bounds_returns_none() -> None:
    details = {"crop_x1": "x", "crop_y1": 0, "crop_x2": 10, "crop_y2": 10}
    assert _crop_from_snapshot(_sample_png_bytes(), details) is None
