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
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from safeschool.api.auth import AuthenticatedUser, get_repository, require_operator
from safeschool.api.schemas import AuditEntryOut, ModuleOut, SourceOut, SystemOut
from safeschool.config import SafeSchoolConfig
from safeschool.storage.repository import Repository

router = APIRouter()

Lang = Literal["tr", "en"]

MEASURED_RESULTS: dict[str, dict[str, str]] = {
    "tr": {
        "fall": "UR Fall demo videosu (tek video): yakalama %100, kesinlik %100, gecikme 3,55 sn",
        "intrusion": "UR Fall demo videosu: yakalama %100, gecikme 3,83 sn",
        "fight": "RWF-2000 doğrulama (400 video): yakalama %71,0, kesinlik %87,7, "
        "yanlış alarm %10,0",
        "weapon": "10.345 el kırpıntısı, eşik 0,36: yakalama %86,0, yanlış alarm %4,7 "
        "(olay düzeyi test bekliyor)",
        "smoke_fire": "14.297 FASDD_CV görüntüsü, eşik 0,40: yakalama %97,0, yanlış alarm %0,5 "
        "(zor negatif test bekliyor)",
    },
    "en": {
        "fall": "UR Fall demo video (single video): recall 100%, precision 100%, delay 3.55 s",
        "intrusion": "UR Fall demo video: recall 100%, delay 3.83 s",
        "fight": "RWF-2000 validation (400 videos): recall 71.0%, precision 87.7%, "
        "false alarms 10.0%",
        "weapon": "10,345 hand crops, threshold 0.36: recall 86.0%, false alarms 4.7% "
        "(event-level test pending)",
        "smoke_fire": "14,297 FASDD_CV images, threshold 0.40: recall 97.0%, false alarms 0.5% "
        "(hard-negative test pending)",
    },
}


def _modules(config: SafeSchoolConfig, lang: Lang = "tr") -> list[ModuleOut]:
    def t(tr: str, en: str) -> str:
        return en if lang == "en" else tr

    measured = MEASURED_RESULTS[lang]
    det = config.detectors
    zones = len(config.zones)
    fight_on = det.fight.verifier_weights is not None
    weapon_on = det.weapon.model_weights is not None and bool(det.weapon.enabled_cameras)
    smoke_on = det.smoke_fire.model_weights is not None
    on = t("Açık", "On")
    off_pending = t("Kapalı · test bekliyor", "Off · test pending")
    return [
        ModuleOut(
            key="pose", name=t("Poz ve takip", "Pose and tracking"), group="davranis",
            state="on", state_label=on,
            how=f"{config.model.pose_weights} + ByteTrack · {t('cihaz', 'device')}: "
            f"{config.model.device}",
        ),
        ModuleOut(
            key="fall", name=t("Düşme ve yerde hareketsizlik", "Fall and lying still"),
            group="davranis", state="on", state_label=on,
            how=t("Gövde açısı, kalça düşüşü, hareketsizlik süresi",
                  "Torso angle, hip drop, time without movement"),
            measured=measured["fall"],
        ),
        ModuleOut(
            key="fight", name=t("Kavga / itişme", "Fight / shoving"), group="davranis",
            state="on" if fight_on else "partial",
            state_label=on if fight_on else t("Yalnızca kural", "Rule only"),
            how=t("Kural aday üretir, iskelet doğrulayıcısı karar verir",
                  "Rules propose candidates, a skeleton verifier decides")
            + ("" if fight_on else t(" · doğrulayıcı kapalı", " · verifier off")),
            measured=measured["fight"],
        ),
        ModuleOut(
            key="intrusion", name=t("Yasak bölgeye giriş", "Restricted zone entry"),
            group="davranis", state="on" if zones else "partial",
            state_label=on if zones else t("Bölge tanımlı değil", "No zone defined"),
            how=t(f"Ayak noktası bölge içinde · {zones} bölge",
                  f"Foot point inside the zone · {zones} zone(s)"),
            measured=measured["intrusion"],
        ),
        ModuleOut(
            key="crowd_panic_climb",
            name=t("Kalabalık, ani dağılma, tırmanma", "Crowd, scattering, climbing"),
            group="davranis", state="on", state_label=on,
            how=t("Kişi sayısı, ortak hız ve çit hattı kuralları",
                  "People count, shared speed and fence-line rules"),
        ),
        ModuleOut(
            key="weapon", name=t("Silah / kesici alet", "Weapon / knife"), group="nesne",
            state="on" if weapon_on else "off",
            state_label=on if weapon_on else off_pending,
            how=t("Bilek çevresi kırpıntısında tabanca, uzun namlulu, bıçak",
                  "Handgun, long gun, knife in a crop around the wrist"),
            measured=measured["weapon"],
        ),
        ModuleOut(
            key="smoke_fire", name=t("Duman / alev", "Smoke / fire"), group="nesne",
            state="on" if smoke_on else "off",
            state_label=on if smoke_on else off_pending,
            how=t("FASDD_CV ile eğitilmiş ayrı model, ≥2 sn süreklilik",
                  "Separate model trained on FASDD_CV, ≥2 s persistence"),
            measured=measured["smoke_fire"],
        ),
        ModuleOut(
            key="vehicle", name=t("Araç girişi", "Vehicle entry"), group="nesne", state="on",
            state_label=on,
            how=f"{det.vehicle.model_weights} (COCO) · "
            + t("yalnızca tanımlı bölgede", "only inside a defined zone"),
        ),
        ModuleOut(
            key="unattended", name=t("Sahipsiz nesne", "Unattended object"), group="nesne",
            state="on", state_label=on,
            how=f"{det.unattended.model_weights} · "
            + t(f"okul saati dışında, {det.unattended.stationary_minutes:g} dk hareketsiz",
                f"outside school hours, still for {det.unattended.stationary_minutes:g} min"),
        ),
    ]


@router.get("/system", response_model=SystemOut)
def system_summary(
    request: Request,
    lang: Lang = Query("tr", description="Metin dili: tr | en"),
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
        modules=_modules(config, lang),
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
