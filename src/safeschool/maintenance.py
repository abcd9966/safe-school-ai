"""Periyodik bakim gorevleri (API surecinde arka planda calisir).

- Zaman asimi: `alerts.timeout_min` icinde kimse bakmayan YENI olaylar,
  onceki oturumlardan kalmis olsalar bile DB'de ZAMAN_ASIMI'na gecer.
  Kayit silinmez.
- Saklama suresi: `retention.days` tanimliysa suresi dolan snapshot'lar
  silinir (`privacy.retention.delete_expired_snapshots`).

Her degisiklik `audit_log`'a "sistem" kullanicisiyla yazilir (CLAUDE.md
Bolum 3, madde 3). Sistem hicbir olayi DOGRULANDI yapmaz (madde 4).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from safeschool.config import SafeSchoolConfig
from safeschool.privacy.retention import delete_expired_snapshots
from safeschool.storage.repository import Repository

logger = logging.getLogger(__name__)

SYSTEM_USER = "sistem"
_SECONDS_PER_MINUTE = 60.0


@dataclass(frozen=True)
class MaintenanceResult:
    timed_out_event_ids: list[int]
    deleted_snapshots: int


def run_maintenance(
    repository: Repository, config: SafeSchoolConfig, now: float
) -> MaintenanceResult:
    cutoff = now - config.alerts.timeout_min * _SECONDS_PER_MINUTE
    timed_out = repository.timeout_new_events_created_before(cutoff, now=now)
    for event_id in timed_out:
        repository.log_audit(
            user=SYSTEM_USER, action="durum_degisti:ZAMAN_ASIMI", event_id=event_id, timestamp=now
        )

    deleted = delete_expired_snapshots(repository, config.retention.days, now=now)
    if deleted:
        repository.log_audit(
            user=SYSTEM_USER,
            action="saklama_temizligi",
            event_id=None,
            timestamp=now,
            meta={"deleted_snapshots": deleted, "retention_days": config.retention.days},
        )

    if timed_out or deleted:
        logger.info("Bakim: %d olay ZAMAN_ASIMI, %d snapshot silindi", len(timed_out), deleted)
    return MaintenanceResult(timed_out_event_ids=timed_out, deleted_snapshots=deleted)
