from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[2] / "dashboard" / "app.py")


def test_app_loads_on_default_page_without_api_running() -> None:
    """API'ye ulasilamasa bile sayfa comeden, API'ye baglanilamadi hatasiyla acilmali."""
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    assert not at.exception


def test_switching_to_each_page_does_not_crash() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    for page in ("Olaylar", "Metrikler", "Ayarlar", "Canli"):
        at.sidebar.radio[0].set_value(page)
        at.run(timeout=15)
        assert not at.exception, f"{page} sayfasi hata verdi"
