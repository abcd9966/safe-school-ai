"""Panel icin yapilandirma ozeti ve olay islem gecmisi.

- `GET /system`: kaynaklar, bolge sayisi, dogrulama kurali, yuk politikasi ve
  modul durumlari (config'ten turetilir). Kisisel veri icermez.
- `GET /events/{id}/audit`: bir olayin islem gecmisi (kim, ne zaman, ne yapti;
  CLAUDE.md Bolum 3 madde 3). Gecmisi okumak ayrica audit'e yazilmaz.

Olculen degerler cevrimdisi testlerden gelir (CLAUDE.md Bolum 2 ve 9); canli
olaylardan hesaplanmaz ve panelde bu sekilde etiketlenir.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException, Request, status

from safeschool.api.auth import AuthenticatedUser, get_repository, require_operator
from safeschool.api.schemas import AuditEntryOut, ModuleOut, SourceOut, SystemOut
from safeschool.config import SafeSchoolConfig
from safeschool.storage.repository import Repository

router = APIRouter()

MEASURED_RESULTS: dict[str, str] = {
    "fall": "UR Fall demo videosu (tek video): yakalama %100, kesinlik %100, gecikme 3,55 sn",
    "intrusion": "UR Fall demo videosu: yakalama %100, gecikme 3,83 sn",
    "fight": "RWF-2000 doğrulama (400 video): yakalama %71,0, kesinlik %87,7, "
    "yanlış alarm %10,0",
    "weapon": "10.345 el kırpıntısı, eşik 0,36: yakalama %86,0, yanlış alarm %4,7 "
    "(olay düzeyi test bekliyor)",
    "smoke_fire": "14.297 FASDD_CV görüntüsü, eşik 0,40: yakalama %97,0, yanlış alarm %0,5 "
    "(zor negatif test bekliyor)",
}


def _modules(config: SafeSchoolConfig) -> list[ModuleOut]:
    det = config.detectors
    zones = len(config.zones)
    fight_on = det.fight.verifier_weights is not None
    weapon_on = det.weapon.model_weights is not None and bool(det.weapon.enabled_cameras)
    smoke_on = det.smoke_fire.model_weights is not None
    return [
        ModuleOut(
            key="pose", name="Poz ve takip", group="davranis", state="on", state_label="Açık",
            how=f"{config.model.pose_weights} + ByteTrack · cihaz: {config.model.device}",
        ),
        ModuleOut(
            key="fall", name="Düşme ve yerde hareketsizlik", group="davranis", state="on",
            state_label="Açık", how="Gövde açısı, kalça düşüşü, hareketsizlik süresi",
            measured=MEASURED_RESULTS["fall"],
        ),
        ModuleOut(
            key="fight", name="Kavga / itişme", group="davranis",
            state="on" if fight_on else "partial",
            state_label="Açık" if fight_on else "Yalnızca kural",
            how="Kural aday üretir, iskelet doğrulayıcısı karar verir"
            + ("" if fight_on else " · doğrulayıcı kapalı"),
            measured=MEASURED_RESULTS["fight"],
        ),
        ModuleOut(
            key="intrusion", name="Yasak bölgeye giriş", group="davranis",
            state="on" if zones else "partial",
            state_label="Açık" if zones else "Bölge tanımlı değil",
            how=f"Ayak noktası bölge içinde · {zones} bölge",
            measured=MEASURED_RESULTS["intrusion"],
        ),
        ModuleOut(
            key="crowd_panic_climb", name="Kalabalık, ani dağılma, tırmanma", group="davranis",
            state="on", state_label="Açık", how="Kişi sayısı, ortak hız ve çit hattı kuralları",
        ),
        ModuleOut(
            key="weapon", name="Silah / kesici alet", group="nesne",
            state="on" if weapon_on else "off",
            state_label="Açık" if weapon_on else "Kapalı · test bekliyor",
            how="Bilek çevresi kırpıntısında tabanca, uzun namlulu, bıçak",
            measured=MEASURED_RESULTS["weapon"],
        ),
        ModuleOut(
            key="smoke_fire", name="Duman / alev", group="nesne",
            state="on" if smoke_on else "off",
            state_label="Açık" if smoke_on else "Kapalı · test bekliyor",
            how="FASDD_CV ile eğitilmiş ayrı model, ≥2 sn süreklilik",
            measured=MEASURED_RESULTS["smoke_fire"],
        ),
        ModuleOut(
            key="vehicle", name="Araç girişi", group="nesne", state="on", state_label="Açık",
            how=f"{det.vehicle.model_weights} (COCO) · yalnızca tanımlı bölgede",
        ),
        ModuleOut(
            key="unattended", name="Sahipsiz nesne", group="nesne", state="on",
            state_label="Açık",
            how=f"{det.unattended.model_weights} · okul saati dışında, "
            f"{det.unattended.stationary_minutes:g} dk hareketsiz",
        ),
    ]


@router.get("/system", response_model=SystemOut)
def system_summary(
    request: Request,
    user: AuthenticatedUser = Depends(require_operator),
) -> SystemOut:
    config: SafeSchoolConfig | None = getattr(request.app.state, "config", None)
    stream_url = os.environ.get("SAFESCHOOL_STREAM_URL") or None
    if config is None:
        return SystemOut(
            config_loaded=False, stream_url=stream_url, sources=[], zone_count=0,
            confirm_k=None, confirm_n=None, cooldown_s=None, load_shedding_enabled=None,
            sheddable=[], modules=[],
        )
    return SystemOut(
        config_loaded=True,
        stream_url=stream_url,
        sources=[SourceOut(id=s.id, max_fps=s.max_fps) for s in config.sources],
        zone_count=len(config.zones),
        confirm_k=config.alerts.confirm_k,
        confirm_n=config.alerts.confirm_n,
        cooldown_s=config.alerts.cooldown_s,
        load_shedding_enabled=config.load_shedding.enabled,
        sheddable=[t.value for t in config.load_shedding.sheddable],
        modules=_modules(config),
    )


@router.get("/events/{event_id}/audit", response_model=list[AuditEntryOut])
def event_audit(
    event_id: int,
    user: AuthenticatedUser = Depends(require_operator),
    repo: Repository = Depends(get_repository),
) -> list[AuditEntryOut]:
    if repo.get_event(event_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Olay bulunamadi")
    return [AuditEntryOut.model_validate(r) for r in repo.list_audit_for_event(event_id)]
