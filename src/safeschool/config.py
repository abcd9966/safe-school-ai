"""YAML config dosyasini pydantic v2 modelleriyle yukleyip dogrular.

Sema CLAUDE.md Bolum 8'deki ornekle eslesir. Esik, sure ve bolge degerleri
burada tanimlanir; kodun baska hicbir yerinde sabit sayi olmamalidir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from safeschool.alerts.models import EventType


class SourceConfig(BaseModel):
    id: str
    uri: str | int
    max_fps: float = Field(gt=0)


class ModelConfig(BaseModel):
    pose_weights: str
    conf: float = Field(gt=0, le=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    # FP16 cikarim (yalnizca CUDA). Agirlik yollari .pt yerine disa aktarilmis
    # .onnx / .engine (TensorRT) dosyasi da olabilir; Ultralytics uzantiya gore
    # dogru arka ucu secer. Format veya hassasiyet degisirse esikler yeniden
    # olculmelidir (bkz. scripts/evaluate.py).
    half: bool = False
    # Bir keypoint'in geometri hesaplarinda (govde acisi, ayak noktasi vb.)
    # guvenilir sayilmasi icin gereken en az guven skoru.
    keypoint_conf_threshold: float = Field(default=0.3, gt=0, le=1)
    smooth_keypoints: bool = True
    smooth_min_cutoff: float = Field(default=1.0, gt=0)
    smooth_beta: float = Field(default=1.5, ge=0)


class ZoneConfig(BaseModel):
    name: str
    camera_id: str
    polygon: list[tuple[float, float]] = Field(min_length=3)
    active_hours: str = "always"


class ScheduleWindowConfig(BaseModel):
    weekdays: str


class ScheduleConfig(BaseModel):
    school_hours: ScheduleWindowConfig
    # Teneffus araliklari ("HH:MM-HH:MM"). Bu pencerelerde kalabalik toplanmasi
    # ve kosusma normaldir; CROWD/PANIC dedektorleri esigi yukseltir (yanlis
    # alarmi azaltir). Dashboard Ayarlar sayfasindan girilip overrides'a yazilir.
    break_times: list[str] = Field(default_factory=list)

    @field_validator("break_times")
    @classmethod
    def _validate_break_times(cls, value: list[str]) -> list[str]:
        for window in value:
            parts = window.strip().split("-")
            if len(parts) != 2:
                raise ValueError(
                    f"Teneffus araligi 'HH:MM-HH:MM' biciminde olmalidir: {window!r}"
                )
            for clock in parts:
                hh, _, mm = clock.strip().partition(":")
                if not (hh.isdigit() and mm.isdigit() and 0 <= int(hh) < 24 and 0 <= int(mm) < 60):
                    raise ValueError(f"Gecersiz saat: {clock!r} (ornek: '10:00-10:15')")
        return value


class FallDetectorConfig(BaseModel):
    torso_angle_deg: float
    aspect_ratio: float
    hip_drop_speed: float
    immobile_seconds: float = Field(gt=0)
    fall_window_s: float = Field(default=1.5, gt=0)
    height_collapse_ratio: float = Field(default=0.5, gt=0, lt=1.0)
    immobile_max_displacement: float = Field(default=0.15, gt=0)


class FightDetectorConfig(BaseModel):
    proximity: float = Field(gt=0)
    wrist_speed: float = Field(gt=0)
    min_duration_s: float = Field(gt=0)
    window_s: float = Field(gt=0)
    critical_duration_s: float = Field(default=5.0, gt=0)
    direction_cos_threshold: float = Field(default=0.3, ge=-1.0, le=1.0)
    overlap_iou_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    # Gozlem araliklari hic kesismeyen iki track (bolunen tek kisi) eslestirilmez.
    require_overlapping_tracks: bool = False
    verifier_weights: str | None = None
    verifier_threshold: float = Field(default=0.5, gt=0, le=1.0)
    # "rule": kural tabanli cift dedektoru (+ istege bagli dogrulayici).
    # "volume": takipten bagimsiz grup iskelet hacmi modeli (fight_volume.py).
    mode: Literal["rule", "volume"] = "rule"
    volume_weights: str | None = None
    volume_threshold: float | None = Field(default=None, gt=0, lt=1.0)  # None: checkpoint'teki
    volume_eval_interval_s: float = Field(default=0.5, gt=0)
    volume_confirm_k: int = Field(default=2, gt=0)
    volume_confirm_n: int = Field(default=3, gt=0)

    @model_validator(mode="after")
    def _volume_needs_weights(self) -> FightDetectorConfig:
        if self.mode == "volume" and not self.volume_weights:
            raise ValueError("fight.mode 'volume' icin fight.volume_weights gereklidir")
        if self.volume_confirm_k > self.volume_confirm_n:
            raise ValueError("fight.volume_confirm_k, volume_confirm_n'den buyuk olamaz")
        return self


class CrowdDetectorConfig(BaseModel):
    min_people: int = Field(gt=0)
    radius: float = Field(gt=0)
    rise_window_s: float = Field(gt=0)
    min_neighbors: int = Field(default=3, ge=1)
    bell_times: list[str] = Field(default_factory=list)
    bell_time_people_multiplier: float = Field(default=1.5, gt=1.0)
    # En yakin gozlemi bundan eski olan track o an kalabaliga sayilmaz (biten track).
    max_observation_gap_s: float = Field(default=0.5, gt=0)


class IntrusionDetectorConfig(BaseModel):
    min_dwell_s: float = Field(gt=0)
    max_gap_s: float = Field(default=0.3, ge=0.0)


class ClimbDetectorConfig(BaseModel):
    """CLAUDE.md Bolum 2. Cit hatti, var olan `zones` poligonlarindan
    biri (ince bir poligon olarak cizilebilir). `min_duration_s`/
    `min_rise_ratio`, topu almak icin cite kisaca uzanmayla gercek
    tirmanmayi ayirmak icin kullanilir."""

    min_duration_s: float = Field(gt=0)
    # Ayak noktasinin bbox yuksekligine gore normalize toplam yukselme orani.
    min_rise_ratio: float = Field(gt=0)


class WeaponPostureConfig(BaseModel):
    """Destekleyici durus sinyali (Bolum 2.1, madde 4): kol one uzatilip
    sabit tutuluyorsa mevcut tespitin skoru artar; tek basina alarm uretmez."""

    enabled: bool = True
    elbow_angle_deg: float = Field(default=150.0, gt=0, le=180)
    min_reach_ratio: float = Field(default=0.3, gt=0)
    steady_frames: int = Field(default=5, gt=0)
    max_wrist_motion_ratio: float = Field(default=0.05, gt=0)
    stale_after_s: float = Field(default=2.0, gt=0)
    score_boost: float = Field(default=0.1, ge=0, le=1)


class WeaponDetectorConfig(BaseModel):
    """CLAUDE.md Bolum 2.1. `model_weights=None` veya `enabled_cameras=[]`
    oldugu surece modul devre disidir (varsayilan): henuz egitilmis,
    hedefleri (Bolum 2.1) tutturan bir model olmadan pilotta acilmaz."""

    model_weights: str | None = None
    conf: float = Field(default=0.5, gt=0, le=1)
    # El kirpintisi boyutu, kisinin bbox yuksekligine gore normalize edilir
    # (CLAUDE.md: "bilek cevresi, kisi boyuna gore normalize").
    crop_size_ratio: float = Field(default=0.5, gt=0)
    # Kenari bu kadar pikselden kisa el kirpintisi modele verilmez. Uzak
    # kisilerin 20-60 px'lik kirpintilarinda silah ayirt edilemez ve olay duzeyi
    # testte yanlis alarmlarin yarisi bunlardan geldi; silahli olaylardaki
    # kirpintilar 82 px ve ustuydu. Silah modulu giris kamerasi (yakin gecis) icindir.
    min_crop_px: int = Field(default=64, ge=0)
    # ROI modeli her pose karesinde calismak zorunda degildir. Atlanan
    # karelerde analiz katmani son sonucu kisa sureli cache'ler.
    interval_s: float = Field(default=0.1, ge=0)
    enabled_cameras: list[str] = Field(default_factory=list)
    posture: WeaponPostureConfig = Field(default_factory=WeaponPostureConfig)


class PanicDetectorConfig(BaseModel):
    """CLAUDE.md Bolum 2. Ortalama hizda ani artis VE hareketin
    ortak bir merkezden disa dogru acilmasi birlikte aranir; sadece hiz
    artisi (hep beraber ayni yone kosma) veya sadece yakinlasma (ayni
    kapiya kosusma) PANIC uretmez."""

    reference_window_s: float = Field(gt=0)
    speed_increase_ratio: float = Field(gt=1.0)
    min_people: int = Field(gt=0)
    divergence_ratio: float = Field(gt=0, le=1.0)
    # Referans hiz sifira cok yakinsa (tam durma), oranin anlamsizca
    # sonsuza gitmesini onlemek icin kullanilan taban deger.
    min_reference_speed: float = Field(default=0.05, gt=0)
    # Zil saatlerinde (teneffus baslangici/bitisi) esik kasitli olarak
    # yukseltilir: oyun/kosusma panikle karismamali (CLAUDE.md).
    bell_times: list[str] = Field(default_factory=list)
    bell_time_speed_multiplier: float = Field(default=1.5, gt=1.0)


class SmokeFireDetectorConfig(BaseModel):
    """CLAUDE.md Bolum 2. `model_weights=None` oldugu surece
    modul devre disidir (varsayilan): D-Fire gibi acik bir veri setiyle
    (lisansi kontrol edilerek) egitilmis bir model olmadan pilotta acilmaz."""

    model_weights: str | None = None
    conf: float = Field(default=0.5, gt=0, le=1)
    interval_s: float = Field(default=0.2, ge=0)


class VehicleDetectorConfig(BaseModel):
    """CLAUDE.md Bolum 2. Hazir COCO siniflarini (car, truck,
    motorcycle, bus) kullanir; ozel egitim gerekmez, bu yuzden (WEAPON'in
    aksine) varsayilan olarak acik olabilir."""

    model_weights: str = "yolo11n.pt"
    conf: float = Field(default=0.4, gt=0, le=1)
    interval_s: float = Field(default=0.2, ge=0)


class UnattendedDetectorConfig(BaseModel):
    """CLAUDE.md Bolum 2. Cok yuksek yanlis alarm riski nedeniyle
    yalnizca secili bolgelerde VE okul saati DISINDA calisir (teneffuste
    yerde duran canta/sirt cantasi normaldir ve bu saatlerde alarm uretmez).
    """

    model_weights: str = "yolo11n.pt"
    conf: float = Field(default=0.4, gt=0, le=1)
    labels: list[str] = Field(default_factory=lambda: ["backpack", "handbag", "suitcase"])
    # Nesnenin "sabit" sayilmasi icin gereken minimum sure (dakika).
    stationary_minutes: float = Field(gt=0)
    # Ayni nesne sayilmasi icin ardisik karelerdeki konumlar arasi izin
    # verilen en fazla mesafe ([0,1] normalize kare koordinatinda).
    match_distance_ratio: float = Field(gt=0)
    # Nesnenin etrafinda kimsenin olmamasi gereken yaricap ([0,1] normalize).
    no_person_radius: float = Field(gt=0)
    # Nesne bu kadar saniye tespit edilemezse (oklüzyon/flicker) izlemesi
    # birakilir.
    max_missed_s: float = Field(gt=0)
    interval_s: float = Field(default=0.2, ge=0)


class DetectorsConfig(BaseModel):
    fall: FallDetectorConfig
    fight: FightDetectorConfig
    crowd: CrowdDetectorConfig
    intrusion: IntrusionDetectorConfig
    weapon: WeaponDetectorConfig = Field(default_factory=WeaponDetectorConfig)
    smoke_fire: SmokeFireDetectorConfig = Field(default_factory=SmokeFireDetectorConfig)
    vehicle: VehicleDetectorConfig = Field(default_factory=VehicleDetectorConfig)
    climb: ClimbDetectorConfig
    panic: PanicDetectorConfig
    unattended: UnattendedDetectorConfig


class ConfirmRuleConfig(BaseModel):
    """Olay turune ozel zamansal dogrulama kurali (alerts.per_type.<TUR>)."""

    confirm_k: int = Field(gt=0)
    confirm_n: int = Field(gt=0)
    min_duration_s: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _k_not_greater_than_n(self) -> ConfirmRuleConfig:
        if self.confirm_k > self.confirm_n:
            raise ValueError("per_type: confirm_k, confirm_n'den buyuk olamaz")
        return self


class AlertsConfig(BaseModel):
    confirm_k: int = Field(gt=0)
    confirm_n: int = Field(gt=0)
    cooldown_s: float = Field(ge=0)
    timeout_min: float = Field(gt=0)
    # Anahtarlar EventType degerleri (FALL, SMOKE_FIRE...). Tanimsiz turler
    # global confirm_k/confirm_n kuralini kullanir.
    per_type: dict[EventType, ConfirmRuleConfig] = Field(default_factory=dict)
    # Bu turlerde ayni kamera+bolgedeki es zamanli adaylar (farkli kisi
    # ciftleri/kumeleri) tek olayda birlesir: bir kavga = bir uyari. Onay
    # (k-of-n) her aday icin ayri yapilir; ilk uyari zamani degismez.
    merge_per_camera: list[EventType] = Field(default_factory=list)

    @field_validator("confirm_n")
    @classmethod
    def _k_not_greater_than_n(cls, v: int, info) -> int:
        k = info.data.get("confirm_k")
        if k is not None and k > v:
            raise ValueError("alerts.confirm_k, alerts.confirm_n'den buyuk olamaz")
        return v


class PrivacyConfig(BaseModel):
    save_clips: bool = False


class RetentionConfig(BaseModel):
    # None = kalici sakla, otomatik silme yok.
    days: int | None = Field(default=None, ge=0)


class StorageConfig(BaseModel):
    # Snapshot + DB yazimini yapan arka plan thread'inin kuyruk boyu. Dolarsa
    # ana dongu bekler (olay kaybedilmez).
    write_queue_size: int = Field(default=64, gt=0)
    # Ayni olay her karede degisebildigi icin DB checkpoint frekansi ayrica
    # sinirlanir; bitis ve onem artisi her zaman hemen yazilir.
    event_update_interval_s: float = Field(default=1.0, gt=0)
    # Pipeline saglik metriklerinin SQLite'a yazilma araligi.
    runtime_status_interval_s: float = Field(default=5.0, gt=0)
    # /health/ready: bir kameranin durum kaydi bundan eskiyse "bayat" sayilir
    # (pipeline durmus, kamera kopmus veya donmus olabilir).
    runtime_stale_after_s: float = Field(default=20.0, gt=0)
    # WebSocket istemcilerinin outbox'u yoklama araligi.
    outbox_poll_interval_s: float = Field(default=0.5, gt=0)
    # Veritabani adresi (SQLAlchemy URL). None: komut satirindaki --db SQLite
    # dosyasi kullanilir (varsayilan, internetsiz). PostgreSQL ornegi:
    # postgresql+psycopg://safeschool:parola@db:5432/safeschool
    db_url: str | None = None


class MaintenanceConfig(BaseModel):
    # API surecindeki arka plan bakim gorevinin (ZAMAN_ASIMI + saklama
    # suresi temizligi) calisma araligi.
    interval_s: float = Field(default=60.0, gt=0)
    # Pipeline'in configs/overrides.yaml degisikligini kontrol etme araligi.
    overrides_poll_s: float = Field(default=5.0, gt=0)


class SupervisorConfig(BaseModel):
    """Coklu kamera denetleyicisi (safeschool.supervisor)."""

    # Coken kamera pipeline'i bu araliklarla yeniden kurulur; son deger
    # sonraki tum denemelerde tekrar kullanilir.
    restart_delays_s: list[float] = Field(default_factory=lambda: [1.0, 5.0, 15.0, 60.0])
    # None: sinirsiz deneme (sahada kamera kendiliginden geri gelebilir).
    max_restarts: int | None = Field(default=None, ge=0)
    # Bekci: calisan bir kamera bu sure boyunca hic kare islemezse (takilmis
    # RTSP, donmus surucu) pipeline durdurulup yeniden kurulur. None: kapali.
    stale_frame_after_s: float | None = Field(default=30.0, gt=0)
    # Bekcinin kameralari kontrol etme araligi.
    watchdog_interval_s: float = Field(default=2.0, gt=0)

    @field_validator("restart_delays_s")
    @classmethod
    def _delays_positive(cls, delays: list[float]) -> list[float]:
        if not delays or any(delay <= 0 for delay in delays):
            raise ValueError("restart_delays_s bos olamaz ve pozitif olmalidir")
        return delays


class InferenceConfig(BaseModel):
    """Ortak cikarim katmani (safeschool.vision.inference)."""

    # Kameralar arasi toplu cikarimda bir ileri geciste en fazla kare sayisi.
    # "auto": coklu kamera modunda kamera sayisi, tek kamerada 1 (toplama yok).
    max_batch: int | Literal["auto"] = "auto"
    # Toplu gecis icin diger kameralarin karesini bekleme suresi (gecikme butcesi).
    max_wait_ms: float = Field(default=5.0, ge=0)

    @field_validator("max_batch")
    @classmethod
    def _batch_positive(cls, value: int | str) -> int | str:
        if isinstance(value, int) and value < 1:
            raise ValueError("max_batch en az 1 olmali")
        return value

    def resolve_max_batch(self, camera_count: int) -> int:
        if self.max_batch == "auto":
            return max(1, camera_count)
        return int(self.max_batch)


# Yuk altinda bile her karede calismasi gereken, hayati olay turleri.
PROTECTED_EVENT_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.FALL,
        EventType.IMMOBILE,
        EventType.FIGHT,
        EventType.WEAPON,
        EventType.SMOKE_FIRE,
    }
)


class LoadSheddingConfig(BaseModel):
    """Yuk altinda oncelik politikasi (kullanici karari, 2026-12-22).

    Kare isleme suresi kaynagin kare butcesini (1 / max_fps) asinca
    `sheddable` turlerin modulleri seyreklesir; korunan turler
    (PROTECTED_EVENT_TYPES) her karede calismaya devam eder."""

    enabled: bool = True
    sheddable: list[EventType] = Field(
        default_factory=lambda: [EventType.VEHICLE, EventType.UNATTENDED, EventType.CROWD]
    )
    # Asiri yukte seyreklesen modul her N karede bir calisir.
    slowdown_factor: int = Field(default=4, ge=2)
    # Ortalama isleme suresi / kare butcesi bu oranin ustunde `enter_after_s`
    # boyunca kalirsa seyreklesme baslar; `exit_ratio` altinda `exit_after_s`
    # kalirsa biter (histerezis: durum hizla gidip gelmez).
    enter_ratio: float = Field(default=1.0, gt=0)
    exit_ratio: float = Field(default=0.7, gt=0)
    enter_after_s: float = Field(default=3.0, ge=0)
    exit_after_s: float = Field(default=10.0, ge=0)

    @field_validator("sheddable")
    @classmethod
    def _protected_types_never_shed(cls, values: list[EventType]) -> list[EventType]:
        protected = sorted(t.value for t in values if t in PROTECTED_EVENT_TYPES)
        if protected:
            raise ValueError(
                f"Hayati olay turleri seyreklestirilemez: {', '.join(protected)}"
            )
        return values

    @model_validator(mode="after")
    def _hysteresis_order(self) -> LoadSheddingConfig:
        if self.exit_ratio >= self.enter_ratio:
            raise ValueError("exit_ratio, enter_ratio'dan kucuk olmali")
        return self


class ApiConfig(BaseModel):
    """API guvenlik ayarlari."""

    # API anahtari (yoksa istemci IP'si) basina dakikalik istek siniri.
    # None: sinir yok. Saglik uclari (/health*) sinira dahil degildir.
    rate_limit_per_minute: int | None = Field(default=240, gt=0)
    # Kisa sureli patlamalara izin verilen ek istek sayisi.
    rate_limit_burst: int = Field(default=40, ge=0)
    # /metrics icin API anahtari istensin mi (Prometheus `authorization`
    # veya `X-API-Key` basligiyla kazir). Yalnizca toplu sayilar icerir.
    metrics_require_auth: bool = True


class SafeSchoolConfig(BaseModel):
    sources: list[SourceConfig] = Field(min_length=1)
    model: ModelConfig
    zones: list[ZoneConfig] = Field(default_factory=list)
    schedule: ScheduleConfig
    detectors: DetectorsConfig
    alerts: AlertsConfig
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    maintenance: MaintenanceConfig = Field(default_factory=MaintenanceConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    load_shedding: LoadSheddingConfig = Field(default_factory=LoadSheddingConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)

    @field_validator("zones")
    @classmethod
    def _zones_reference_known_sources(cls, zones: list[ZoneConfig], info) -> list[ZoneConfig]:
        sources: list[SourceConfig] = info.data.get("sources") or []
        known_ids = {source.id for source in sources}
        for zone in zones:
            if zone.camera_id not in known_ids:
                raise ValueError(
                    f"zones.{zone.name}.camera_id tanimsiz bir kaynaga isaret ediyor: "
                    f"'{zone.camera_id}'"
                )
        return zones

    @field_validator("detectors")
    @classmethod
    def _weapon_enabled_cameras_reference_known_sources(
        cls, detectors: DetectorsConfig, info
    ) -> DetectorsConfig:
        sources: list[SourceConfig] = info.data.get("sources") or []
        known_ids = {source.id for source in sources}
        for camera_id in detectors.weapon.enabled_cameras:
            if camera_id not in known_ids:
                raise ValueError(
                    f"detectors.weapon.enabled_cameras tanimsiz bir kaynaga isaret ediyor: "
                    f"'{camera_id}'"
                )
        return detectors


def deep_merge(base: dict, override: dict) -> dict:
    """`override`'i `base` uzerine ozyinelemeli birlestirir (yeni sozluk doner).

    Sozluk degerleri derinlemesine birlesir; diger her sey (liste dahil) uzerine
    yazilir. Dashboard'dan gelen overrides dosyasini taban config'e uygulamak icin."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(
    path: str | Path, overrides_path: str | Path | None = None
) -> SafeSchoolConfig:
    """Config YAML dosyasini okur ve dogrular; hata durumunda acik mesaj verir.

    `overrides_path` verilir ve dosya varsa, icerigi taban config uzerine
    derinlemesine birlestirilir (dashboard Ayarlar sayfasinin yazdigi dosya)."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config dosyasi bulunamadi: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config dosyasi bos veya gecersiz: {config_path}")

    if overrides_path is not None:
        ov_path = Path(overrides_path)
        if ov_path.exists():
            with ov_path.open("r", encoding="utf-8") as f:
                overrides = yaml.safe_load(f)
            if isinstance(overrides, dict):
                raw = deep_merge(raw, overrides)

    try:
        return SafeSchoolConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Config dogrulama hatasi ({config_path}):\n{exc}") from exc
