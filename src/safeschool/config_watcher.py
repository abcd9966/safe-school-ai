"""Calisan pipeline icin overrides dosyasi izleyicisi.

Dashboard Ayarlar sayfasi teneffus saatlerini `configs/overrides.yaml`'a
yazar. Bu izleyici dosyanin degisiklik zamanini (mtime) belirli araliklarla
kontrol eder; degistiyse config'i yeniden yukleyip dogrular. Gecersiz bir
dosya mevcut ayarlari bozmaz: uyari loglanir, eski config kullanilmaya devam eder.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

from safeschool.config import SafeSchoolConfig, load_config

logger = logging.getLogger(__name__)


class OverridesWatcher:
    def __init__(
        self,
        config_path: str | Path,
        overrides_path: str | Path,
        poll_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config_path = Path(config_path)
        self._overrides_path = Path(overrides_path)
        self._poll_s = poll_s
        self._clock = clock
        self._last_check = clock()
        self._last_mtime = self._current_mtime()

    def _current_mtime(self) -> float | None:
        try:
            return self._overrides_path.stat().st_mtime
        except FileNotFoundError:
            return None

    def poll(self) -> SafeSchoolConfig | None:
        """Dosya degistiyse yeni (dogrulanmis) config'i, aksi halde None dondurur."""
        now = self._clock()
        if now - self._last_check < self._poll_s:
            return None
        self._last_check = now

        mtime = self._current_mtime()
        if mtime == self._last_mtime:
            return None
        self._last_mtime = mtime

        try:
            config = load_config(self._config_path, overrides_path=self._overrides_path)
        except (ValueError, OSError) as exc:
            logger.warning("Overrides yeniden yuklenemedi, eski ayarlar korunuyor: %s", exc)
            return None
        logger.info("Overrides degisti, ayarlar yeniden yuklendi: %s", self._overrides_path)
        return config
