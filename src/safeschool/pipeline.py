"""Faz 1-5'i uctan uca baglayan orkestrator.

video okuma -> poz/takip -> zaman analizi/dedektorler -> alarm yoneticisi
-> kayit. Kullanicinin acik talimatiyla bu prototipte anonimlestirme
yapilmaz; snapshot'lar ham kaydedilir (CLAUDE.md Bolum 3 madde 2: olay
goruntuleri varsayilan olarak kalici saklanir).

Gercek alt bilesenler `Pipeline.from_config` ile kurulur. `Pipeline`'in
kendisi somut siniflara (VideoSource, PoseTracker) degil, asagidaki dar
Protocol'lere baglidir; boylece testlerde gercek model/kamera olmadan
sahte nesnelerle calisabilir.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np

from safeschool.alerts.manager import AlertManager, ConfirmRule
from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.detectors.climb import ClimbDetector
from safeschool.analysis.detectors.crowd import CrowdDetector
from safeschool.analysis.detectors.fall import FallDetector
from safeschool.analysis.detectors.fight import FightDetector
from safeschool.analysis.detectors.fight_volume import VolumeFightDetector
from safeschool.analysis.detectors.intrusion import IntrusionDetector
from safeschool.analysis.detectors.panic import PanicDetector
from safeschool.analysis.detectors.smoke_fire import SmokeFireDetector
from safeschool.analysis.detectors.unattended import UnattendedDetector
from safeschool.analysis.detectors.vehicle import VehicleDetector
from safeschool.analysis.detectors.weapon import WeaponDetector
from safeschool.analysis.fight_volume import VolumeFightClassifier
from safeschool.analysis.pose_fight_classifier import TorchPoseFightVerifier
from safeschool.analysis.runtime import (
    CallableFrameProducer,
    CandidateOrchestrator,
    FrameContext,
    LoadGovernor,
    ScheduledProducer,
    SheddableProducer,
    TrackCandidateProducer,
)
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.analysis.weapon_posture import ArmPostureTracker
from safeschool.config import SafeSchoolConfig, SourceConfig
from safeschool.config_watcher import OverridesWatcher
from safeschool.ingest.video_source import Frame, VideoSource
from safeschool.storage.db import create_session_factory
from safeschool.storage.event_writer import AsyncEventWriter, SyncEventWriter
from safeschool.storage.repository import EventProvenance, Repository, RuntimeStatus
from safeschool.vision.inference import ModelRegistry
from safeschool.vision.object_detector import (
    ConfidenceFilteredDetector,
    FrameCachedObjectDetector,
    ObjectDetectorProtocol,
    YoloObjectDetector,
)
from safeschool.vision.pose_detector import PersonObservation
from safeschool.vision.smoke_fire_detector import YoloSmokeFireDetector
from safeschool.vision.tracker import PoseTracker
from safeschool.vision.weapon_detector import YoloWeaponDetector

logger = logging.getLogger(__name__)


class VideoSourceProtocol(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def read(self, timeout: float = 1.0) -> Frame | None: ...
    @property
    def ended(self) -> bool: ...


class PoseTrackerProtocol(Protocol):
    def track(
        self, image: np.ndarray, timestamp: float, frame_index: int
    ) -> list[PersonObservation]: ...


def _track_buffer_window_seconds(config: SafeSchoolConfig) -> float:
    """Tum dedektorlerin en uzun geriye-bakis ihtiyacina gore pencereyi
    hesaplar; sabit bir sure kodda gomulmez, config'ten turetilir."""
    margin = 5.0
    return max(
        config.detectors.fall.immobile_seconds + config.detectors.fall.fall_window_s + margin,
        config.detectors.intrusion.min_dwell_s + margin,
        max(
            config.detectors.fight.window_s,
            config.detectors.fight.critical_duration_s * 1.5,
        )
        + margin,
        config.detectors.crowd.rise_window_s + margin,
        config.detectors.climb.min_duration_s + margin,
        2 * config.detectors.panic.reference_window_s + margin,
    )


def build_fight_detector(
    config: SafeSchoolConfig, fight_verifier: TorchPoseFightVerifier | None = None
) -> BaseDetector:
    """fight.mode'a gore kural tabanli ya da iskelet hacmi kavga dedektoru."""
    fight_cfg = config.detectors.fight
    if fight_cfg.mode == "volume":
        assert fight_cfg.volume_weights is not None  # config dogrulamasi garanti eder
        classifier = VolumeFightClassifier(fight_cfg.volume_weights, device=config.model.device)
        threshold = (
            fight_cfg.volume_threshold
            if fight_cfg.volume_threshold is not None
            else classifier.default_threshold
        )
        return VolumeFightDetector(
            classifier=classifier,
            threshold=threshold,
            eval_interval_s=fight_cfg.volume_eval_interval_s,
            confirm_k=fight_cfg.volume_confirm_k,
            confirm_n=fight_cfg.volume_confirm_n,
            critical_duration_s=fight_cfg.critical_duration_s,
        )
    return FightDetector(
        proximity=fight_cfg.proximity,
        wrist_speed=fight_cfg.wrist_speed,
        min_duration_s=fight_cfg.min_duration_s,
        window_s=fight_cfg.window_s,
        keypoint_conf_threshold=config.model.keypoint_conf_threshold,
        critical_duration_s=fight_cfg.critical_duration_s,
        direction_cos_threshold=fight_cfg.direction_cos_threshold,
        overlap_iou_threshold=fight_cfg.overlap_iou_threshold,
        require_overlapping_tracks=fight_cfg.require_overlapping_tracks,
        verifier=fight_verifier,
        verifier_threshold=fight_cfg.verifier_threshold,
    )


def schedule_bell_times(config: SafeSchoolConfig) -> tuple[list[str], list[str]]:
    """CROWD ve PANIC icin (zil saatleri + teneffus araliklari) listelerini dondurur."""
    break_times = list(config.schedule.break_times)
    return (
        list(config.detectors.crowd.bell_times) + break_times,
        list(config.detectors.panic.bell_times) + break_times,
    )


def build_detectors(config: SafeSchoolConfig, camera_id: str) -> list[BaseDetector]:
    conf_th = config.model.keypoint_conf_threshold
    zones_for_camera = [zone for zone in config.zones if zone.camera_id == camera_id]
    # Merkezi teneffus araliklari (schedule.break_times) + dedektore ozel zil
    # saatleri birlikte kullanilir: her ikisinde de CROWD/PANIC esigi yukselir.
    crowd_bell_times, panic_bell_times = schedule_bell_times(config)
    fight_cfg = config.detectors.fight
    fight_verifier = None
    if fight_cfg.verifier_weights is not None:
        if Path(fight_cfg.verifier_weights).is_file():
            fight_verifier = TorchPoseFightVerifier(
                weights=fight_cfg.verifier_weights,
                device=config.model.device,
                min_confidence=conf_th,
            )
        else:
            # Agirlik dosyasi git'e girmez; yoksa sistem yine calisir ama
            # kavga yalnizca kuralla aranir (daha fazla yanlis alarm).
            logger.warning(
                "Kavga dogrulayicisi bulunamadi (%s); kavga yalnizca kuralla aranacak.",
                fight_cfg.verifier_weights,
            )
    return [
        IntrusionDetector(
            zones=zones_for_camera,
            min_dwell_s=config.detectors.intrusion.min_dwell_s,
            keypoint_conf_threshold=conf_th,
            max_gap_s=config.detectors.intrusion.max_gap_s,
        ),
        FallDetector(
            torso_angle_deg=config.detectors.fall.torso_angle_deg,
            aspect_ratio=config.detectors.fall.aspect_ratio,
            hip_drop_speed=config.detectors.fall.hip_drop_speed,
            immobile_seconds=config.detectors.fall.immobile_seconds,
            keypoint_conf_threshold=conf_th,
            fall_window_s=config.detectors.fall.fall_window_s,
            height_collapse_ratio=config.detectors.fall.height_collapse_ratio,
            immobile_max_displacement=config.detectors.fall.immobile_max_displacement,
        ),
        CrowdDetector(
            min_people=config.detectors.crowd.min_people,
            radius=config.detectors.crowd.radius,
            rise_window_s=config.detectors.crowd.rise_window_s,
            keypoint_conf_threshold=conf_th,
            min_neighbors=config.detectors.crowd.min_neighbors,
            bell_times=crowd_bell_times,
            bell_time_people_multiplier=config.detectors.crowd.bell_time_people_multiplier,
            max_observation_gap_s=config.detectors.crowd.max_observation_gap_s,
        ),
        build_fight_detector(config, fight_verifier),
        ClimbDetector(
            zones=zones_for_camera,
            min_duration_s=config.detectors.climb.min_duration_s,
            min_rise_ratio=config.detectors.climb.min_rise_ratio,
            keypoint_conf_threshold=conf_th,
        ),
        PanicDetector(
            reference_window_s=config.detectors.panic.reference_window_s,
            speed_increase_ratio=config.detectors.panic.speed_increase_ratio,
            min_people=config.detectors.panic.min_people,
            divergence_ratio=config.detectors.panic.divergence_ratio,
            min_reference_speed=config.detectors.panic.min_reference_speed,
            bell_times=panic_bell_times,
            bell_time_speed_multiplier=config.detectors.panic.bell_time_speed_multiplier,
            keypoint_conf_threshold=conf_th,
        ),
    ]


def build_alert_manager(config: SafeSchoolConfig) -> AlertManager:
    """Config'teki global ve olay turune ozel onay kurallariyla AlertManager kurar."""
    alerts = config.alerts
    return AlertManager(
        confirm_k=alerts.confirm_k,
        confirm_n=alerts.confirm_n,
        cooldown_s=alerts.cooldown_s,
        timeout_min=alerts.timeout_min,
        per_type={
            event_type: ConfirmRule(
                confirm_k=rule.confirm_k,
                confirm_n=rule.confirm_n,
                min_duration_s=rule.min_duration_s,
            )
            for event_type, rule in alerts.per_type.items()
        },
        merge_per_camera=alerts.merge_per_camera,
    )


def build_event_provenance(
    config: SafeSchoolConfig, camera_id: str, pipeline_run_id: str
) -> EventProvenance:
    """Olayin hangi model/config/bolge tanimiyla uretildigini kaydeder.

    Hash'ler kisa (12 hex) tutulur: amac kriptografik degil, iki olayin ayni
    ayarlarla uretilip uretilmedigini raporlarda ayirt edebilmektir."""
    config_json = config.model_dump_json()
    zones = [zone.model_dump(mode="json") for zone in config.zones if zone.camera_id == camera_id]
    zone_json = json.dumps(zones, sort_keys=True)
    models = [Path(config.model.pose_weights).name]
    for name, weights in (
        ("weapon", config.detectors.weapon.model_weights),
        ("smoke_fire", config.detectors.smoke_fire.model_weights),
        ("vehicle", config.detectors.vehicle.model_weights),
    ):
        if weights:
            models.append(f"{name}={Path(weights).name}")
    return EventProvenance(
        model_version=";".join(models),
        config_hash=hashlib.sha256(config_json.encode("utf-8")).hexdigest()[:12],
        zone_version=hashlib.sha256(zone_json.encode("utf-8")).hexdigest()[:12],
        pipeline_run_id=pipeline_run_id,
    )


def restore_alert_state(
    alert_manager: AlertManager,
    repository: Repository,
    camera_id: str,
    config: SafeSchoolConfig,
    now: float,
) -> int:
    """DB'deki acik, track'siz olaylarin cooldown'unu AlertManager'a geri yukler.

    Olayin DB'deki `last_seen_at` checkpoint'i kullanilir (eski kayitlarda
    gecis sirasinda `created_at`/`ended_at` ile doldurulur)."""
    records = repository.list_open_events_for_camera(
        camera_id, created_after=now - config.alerts.cooldown_s
    )
    events = [
        Event(
            id=record.id,
            event_type=EventType(record.event_type),
            severity=Severity(record.severity),
            status=EventStatus(record.status),
            score=record.score,
            camera_id=record.camera_id,
            track_ids=tuple(record.track_ids),
            started_at=record.started_at,
            last_seen_at=record.last_seen_at or record.created_at,
            zone_name=record.zone_name,
            details=dict(record.details),
            event_key=record.event_key,
            ended_at=record.ended_at,
        )
        for record in records
    ]
    restored = alert_manager.restore_active_events(events, now=now)
    if restored:
        logger.info("%d aktif olayin cooldown durumu geri yuklendi (kamera=%s)",
                    restored, camera_id)
    return restored


def _shared(
    registry: ModelRegistry | None,
    weights: str,
    conf: float,
    config: SafeSchoolConfig,
    *,
    batched: bool = True,
):  # noqa: ANN202 - Predictor | None
    """Registry varsa paylasilan modeli, yoksa None (sarmalayici kendi modelini yukler)."""
    if registry is None:
        return None
    return registry.get(
        weights, conf=conf, device=config.model.device, half=config.model.half, batched=batched
    )


# Bir uretici hangi olay turlerini uretir: yuk politikasinda yalnizca TUM turleri
# seyreklestirilebilir olan uretici seyreklesir. Listede olmayan uretici korunur.
PRODUCER_EVENT_TYPES: dict[str, frozenset[EventType]] = {
    "IntrusionDetector": frozenset({EventType.INTRUSION}),
    "FallDetector": frozenset({EventType.FALL, EventType.IMMOBILE}),
    "CrowdDetector": frozenset({EventType.CROWD}),
    "FightDetector": frozenset({EventType.FIGHT}),
    "VolumeFightDetector": frozenset({EventType.FIGHT}),
    "ClimbDetector": frozenset({EventType.CLIMB}),
    "PanicDetector": frozenset({EventType.PANIC}),
    "weapon": frozenset({EventType.WEAPON}),
    "vehicle": frozenset({EventType.VEHICLE}),
    "unattended": frozenset({EventType.UNATTENDED}),
    "smoke_fire": frozenset({EventType.SMOKE_FIRE}),
}


def is_sheddable(producer_name: str, sheddable: frozenset[EventType]) -> bool:
    types = PRODUCER_EVENT_TYPES.get(producer_name)
    return bool(types) and types <= sheddable


def build_load_governor(
    config: SafeSchoolConfig, source: SourceConfig, realtime: bool = True
) -> LoadGovernor | None:
    """Kaynagin kare butcesine (1 / max_fps) gore yuk yoneticisi kurar.

    Beklemesiz tekrar oynatmada (realtime=False) kurulmaz: orada amac
    deterministik sonuctur, gercek zaman butcesi yoktur."""
    shedding = config.load_shedding
    if not shedding.enabled or not shedding.sheddable or not realtime:
        return None
    return LoadGovernor(
        frame_budget_ms=1000.0 / source.max_fps,
        enter_ratio=shedding.enter_ratio,
        exit_ratio=shedding.exit_ratio,
        enter_after_s=shedding.enter_after_s,
        exit_after_s=shedding.exit_after_s,
    )


def build_weapon_detector(
    config: SafeSchoolConfig, camera_id: str, registry: ModelRegistry | None = None
) -> WeaponDetector | None:
    """WEAPON modulu varsayilan olarak kapalidir (CLAUDE.md Bolum 2.1):
    yalnizca bir model agirligi tanimliysa VE bu kamera
    `enabled_cameras` icindeyse kurulur."""
    weapon_config = config.detectors.weapon
    if weapon_config.model_weights is None or camera_id not in weapon_config.enabled_cameras:
        return None

    posture_cfg = weapon_config.posture
    posture = (
        ArmPostureTracker(
            elbow_angle_deg=posture_cfg.elbow_angle_deg,
            min_reach_ratio=posture_cfg.min_reach_ratio,
            steady_frames=posture_cfg.steady_frames,
            max_wrist_motion_ratio=posture_cfg.max_wrist_motion_ratio,
            stale_after_s=posture_cfg.stale_after_s,
            min_confidence=config.model.keypoint_conf_threshold,
        )
        if posture_cfg.enabled
        else None
    )

    return WeaponDetector(
        detector=YoloWeaponDetector(
            weights=weapon_config.model_weights,
            conf=weapon_config.conf,
            device=config.model.device,
            half=config.model.half,
            predictor=_shared(
                registry, weapon_config.model_weights, weapon_config.conf, config, batched=False
            ),
        ),
        crop_size_ratio=weapon_config.crop_size_ratio,
        keypoint_conf_threshold=config.model.keypoint_conf_threshold,
        enabled_cameras=weapon_config.enabled_cameras,
        posture=posture,
        posture_score_boost=posture_cfg.score_boost,
        min_crop_px=weapon_config.min_crop_px,
    )


def build_smoke_fire_detector(
    config: SafeSchoolConfig, registry: ModelRegistry | None = None
) -> SmokeFireDetector | None:
    """SMOKE_FIRE modulu varsayilan olarak kapalidir (CLAUDE.md Bolum 2):
    yalnizca bir model agirligi tanimliysa kurulur. WEAPON'in aksine belirli
    kameralara kisitlanmaz (yangin herhangi bir kamerada olusabilir)."""
    smoke_fire_config = config.detectors.smoke_fire
    if smoke_fire_config.model_weights is None:
        return None

    return SmokeFireDetector(
        detector=YoloSmokeFireDetector(
            weights=smoke_fire_config.model_weights,
            conf=smoke_fire_config.conf,
            device=config.model.device,
            half=config.model.half,
            predictor=_shared(
                registry, smoke_fire_config.model_weights, smoke_fire_config.conf, config
            ),
        )
    )


def build_object_detectors(
    config: SafeSchoolConfig, camera_id: str, registry: ModelRegistry | None = None
) -> tuple[ObjectDetectorProtocol | None, ObjectDetectorProtocol | None]:
    """VEHICLE ve UNATTENDED icin (vehicle, unattended) nesne dedektorlerini kurar.

    Iki modul ayni agirligi kullaniyorsa tek bir YOLO ornegi, dusuk olan
    guven esigiyle yuklenir; kare basina tek `predict()` sonucu paylasilir
    ve her modul kendi esigiyle suzer. Bolge yoksa hicbiri kurulmaz."""
    if not any(zone.camera_id == camera_id for zone in config.zones):
        return None, None

    vehicle_config = config.detectors.vehicle
    unattended_config = config.detectors.unattended
    device = config.model.device

    if vehicle_config.model_weights == unattended_config.model_weights:
        shared_conf = min(vehicle_config.conf, unattended_config.conf)
        shared = FrameCachedObjectDetector(
            YoloObjectDetector(
                weights=vehicle_config.model_weights,
                conf=shared_conf,
                device=device,
                half=config.model.half,
                predictor=_shared(registry, vehicle_config.model_weights, shared_conf, config),
            )
        )
        return (
            ConfidenceFilteredDetector(shared, vehicle_config.conf),
            ConfidenceFilteredDetector(shared, unattended_config.conf),
        )

    return (
        YoloObjectDetector(
            weights=vehicle_config.model_weights,
            conf=vehicle_config.conf,
            device=device,
            half=config.model.half,
            predictor=_shared(
                registry, vehicle_config.model_weights, vehicle_config.conf, config
            ),
        ),
        YoloObjectDetector(
            weights=unattended_config.model_weights,
            conf=unattended_config.conf,
            device=device,
            half=config.model.half,
            predictor=_shared(
                registry, unattended_config.model_weights, unattended_config.conf, config
            ),
        ),
    )


def build_vehicle_detector(
    config: SafeSchoolConfig,
    camera_id: str,
    object_detector: ObjectDetectorProtocol | None = None,
) -> VehicleDetector | None:
    """VEHICLE, bu kamera icin tanimli bolge yoksa kurulmaz (gereksiz
    YOLO modeli yuklenmez)."""
    zones_for_camera = [zone for zone in config.zones if zone.camera_id == camera_id]
    if not zones_for_camera:
        return None

    vehicle_config = config.detectors.vehicle
    return VehicleDetector(
        detector=object_detector
        or YoloObjectDetector(
            weights=vehicle_config.model_weights,
            conf=vehicle_config.conf,
            device=config.model.device,
            half=config.model.half,
        ),
        zones=zones_for_camera,
        school_hours=config.schedule.school_hours.weekdays,
    )


def build_unattended_detector(
    config: SafeSchoolConfig,
    camera_id: str,
    object_detector: ObjectDetectorProtocol | None = None,
) -> UnattendedDetector | None:
    """UNATTENDED, bu kamera icin tanimli bolge yoksa kurulmaz (CLAUDE.md:
    yalnizca secili bolgelerde calisir)."""
    zones_for_camera = [zone for zone in config.zones if zone.camera_id == camera_id]
    if not zones_for_camera:
        return None

    unattended_config = config.detectors.unattended
    return UnattendedDetector(
        detector=object_detector
        or YoloObjectDetector(
            weights=unattended_config.model_weights,
            conf=unattended_config.conf,
            device=config.model.device,
            half=config.model.half,
        ),
        zones=zones_for_camera,
        school_hours=config.schedule.school_hours.weekdays,
        stationary_minutes=unattended_config.stationary_minutes,
        match_distance_ratio=unattended_config.match_distance_ratio,
        no_person_radius=unattended_config.no_person_radius,
        max_missed_s=unattended_config.max_missed_s,
        labels=unattended_config.labels,
        keypoint_conf_threshold=config.model.keypoint_conf_threshold,
    )


class EventWriterProtocol(Protocol):
    def submit(self, image: np.ndarray, event: Event, created_at: float) -> None: ...

    def update(self, event: Event, updated_at: float) -> None: ...

    def close(self) -> None: ...

    @property
    def pending(self) -> int: ...

    @property
    def failures(self) -> int: ...


class Pipeline:
    def __init__(
        self,
        video_source: VideoSourceProtocol,
        tracker: PoseTrackerProtocol,
        track_buffer: TrackBuffer,
        detectors: Sequence[BaseDetector],
        alert_manager: AlertManager,
        repository: Repository,
        camera_id: str,
        snapshot_dir: Path,
        weapon_detector: WeaponDetector | None = None,
        vehicle_detector: VehicleDetector | None = None,
        unattended_detector: UnattendedDetector | None = None,
        smoke_fire_detector: SmokeFireDetector | None = None,
        weapon_interval_s: float = 0.0,
        vehicle_interval_s: float = 0.0,
        unattended_interval_s: float = 0.0,
        smoke_fire_interval_s: float = 0.0,
        event_update_interval_s: float = 1.0,
        runtime_status_interval_s: float = 5.0,
        config_watcher: OverridesWatcher | None = None,
        frame_observer: Callable[[Frame, list[PersonObservation], list[Event]], None]
        | None = None,
        event_writer: EventWriterProtocol | None = None,
        pipeline_run_id: str | None = None,
        load_governor: LoadGovernor | None = None,
        sheddable: frozenset[EventType] = frozenset(),
        slowdown_factor: int = 4,
    ) -> None:
        self._video_source = video_source
        self._tracker = tracker
        self._track_buffer = track_buffer
        self._detectors = list(detectors)
        self._alert_manager = alert_manager
        self._repository = repository
        self._camera_id = camera_id
        self._snapshot_dir = snapshot_dir
        self._config_watcher = config_watcher
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._event_writer: EventWriterProtocol = event_writer or SyncEventWriter(
            repository, snapshot_dir
        )
        self._weapon_detector = weapon_detector
        self._vehicle_detector = vehicle_detector
        self._unattended_detector = unattended_detector
        self._smoke_fire_detector = smoke_fire_detector
        self._frame_observer = frame_observer
        self._event_update_interval_s = event_update_interval_s
        self._runtime_status_interval_s = runtime_status_interval_s
        self._pipeline_run_id = pipeline_run_id or uuid4().hex
        self._last_event_persisted: dict[str, tuple[float, Severity, float | None]] = {}
        self._last_runtime_report_at: float | None = None
        self._last_inference_ms: float | None = None
        self._last_frame_latency_ms: float | None = None
        self._stop_requested = threading.Event()
        self._load_governor = load_governor
        self._last_progress_monotonic = time.monotonic()

        producers = [TrackCandidateProducer(detector) for detector in self._detectors]
        if self._weapon_detector is not None:
            producers.append(
                ScheduledProducer(
                    CallableFrameProducer(
                        "weapon",
                        lambda context: self._weapon_detector.evaluate_frame(
                            context.observations,
                            context.image,
                            camera_id=context.camera_id,
                            now=context.timestamp,
                        ),
                    ),
                    weapon_interval_s,
                )
            )
        if self._vehicle_detector is not None:
            producers.append(
                ScheduledProducer(
                    CallableFrameProducer(
                        "vehicle",
                        lambda context: self._vehicle_detector.evaluate_frame(
                            context.image, camera_id=context.camera_id, now=context.timestamp
                        ),
                    ),
                    vehicle_interval_s,
                )
            )
        if self._unattended_detector is not None:
            producers.append(
                ScheduledProducer(
                    CallableFrameProducer(
                        "unattended",
                        lambda context: self._unattended_detector.evaluate_frame(
                            context.observations,
                            context.image,
                            camera_id=context.camera_id,
                            now=context.timestamp,
                        ),
                    ),
                    unattended_interval_s,
                )
            )
        if self._smoke_fire_detector is not None:
            producers.append(
                ScheduledProducer(
                    CallableFrameProducer(
                        "smoke_fire",
                        lambda context: self._smoke_fire_detector.evaluate_frame(
                            context.image, camera_id=context.camera_id, now=context.timestamp
                        ),
                    ),
                    smoke_fire_interval_s,
                )
            )
        if load_governor is not None:
            producers = [
                SheddableProducer(producer, load_governor, slowdown_factor)
                if is_sheddable(producer.name, sheddable)
                else producer
                for producer in producers
            ]
        self._candidate_orchestrator = CandidateOrchestrator(producers)

        self._first_frame_timestamp: float | None = None
        self._last_frame_timestamp: float | None = None
        self._frames_processed = 0

    @property
    def repository(self) -> Repository:
        return self._repository

    @property
    def first_frame_timestamp(self) -> float | None:
        return self._first_frame_timestamp

    @property
    def last_frame_timestamp(self) -> float | None:
        return self._last_frame_timestamp

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def last_progress_monotonic(self) -> float:
        """Son islenen karenin (veya run baslangicinin) monotonik zamani; bekci kullanir."""
        return self._last_progress_monotonic

    @property
    def load_shedding_active(self) -> bool:
        return self._load_governor is not None and self._load_governor.shedding

    @property
    def producer_names(self) -> tuple[str, ...]:
        return self._candidate_orchestrator.producer_names

    @classmethod
    def from_config(
        cls,
        config: SafeSchoolConfig,
        source: SourceConfig,
        db_path: str,
        snapshot_dir: str,
        frame_observer: Callable[[Frame, list[PersonObservation], list[Event]], None]
        | None = None,
        config_watcher: OverridesWatcher | None = None,
        registry: ModelRegistry | None = None,
        realtime: bool = True,
    ) -> Pipeline:
        """`registry` verilirse modeller onunla paylasilir (coklu kamera);
        verilmezse bu pipeline'a ozel, toplamasiz bir registry kurulur."""
        registry = registry or ModelRegistry(max_batch=1)
        vehicle_objects, unattended_objects = build_object_detectors(
            config, source.id, registry
        )
        repository = Repository(create_session_factory(config.storage.db_url or db_path))
        pipeline_run_id = uuid4().hex
        provenance = build_event_provenance(config, source.id, pipeline_run_id)
        alert_manager = build_alert_manager(config)
        restore_alert_state(alert_manager, repository, source.id, config, now=time.time())
        return cls(
            video_source=VideoSource(source.uri, max_fps=source.max_fps, realtime=realtime),
            tracker=PoseTracker(
                predictor=registry.get(
                    config.model.pose_weights,
                    conf=config.model.conf,
                    device=config.model.device,
                    half=config.model.half,
                ),
            ),
            track_buffer=TrackBuffer(
                window_seconds=_track_buffer_window_seconds(config),
                smooth_keypoints=config.model.smooth_keypoints,
                min_cutoff=config.model.smooth_min_cutoff,
                beta=config.model.smooth_beta,
                min_confidence=config.model.keypoint_conf_threshold,
            ),
            detectors=build_detectors(config, source.id),
            alert_manager=alert_manager,
            repository=repository,
            camera_id=source.id,
            snapshot_dir=Path(snapshot_dir),
            weapon_detector=build_weapon_detector(config, source.id, registry),
            vehicle_detector=build_vehicle_detector(config, source.id, vehicle_objects),
            unattended_detector=build_unattended_detector(
                config, source.id, unattended_objects
            ),
            smoke_fire_detector=build_smoke_fire_detector(config, registry),
            weapon_interval_s=config.detectors.weapon.interval_s,
            vehicle_interval_s=config.detectors.vehicle.interval_s,
            unattended_interval_s=config.detectors.unattended.interval_s,
            smoke_fire_interval_s=config.detectors.smoke_fire.interval_s,
            event_update_interval_s=config.storage.event_update_interval_s,
            runtime_status_interval_s=config.storage.runtime_status_interval_s,
            config_watcher=config_watcher,
            frame_observer=frame_observer,
            event_writer=AsyncEventWriter(
                repository,
                Path(snapshot_dir),
                max_queue=config.storage.write_queue_size,
                provenance=provenance,
            ),
            pipeline_run_id=pipeline_run_id,
            load_governor=build_load_governor(config, source, realtime),
            sheddable=frozenset(config.load_shedding.sheddable),
            slowdown_factor=config.load_shedding.slowdown_factor,
        )

    def run(self, max_frames: int | None = None) -> list[Event]:
        self._video_source.start()
        self._last_progress_monotonic = time.monotonic()
        all_new_events: list[Event] = []
        processed = 0
        try:
            while (max_frames is None or processed < max_frames) and not (
                self._stop_requested.is_set()
            ):
                frame = self._video_source.read(timeout=0.3)
                if frame is None:
                    if self._video_source.ended:
                        break
                    continue
                all_new_events.extend(self.process_frame(frame))
                processed += 1
        finally:
            self._video_source.stop()
            self.close()
        return all_new_events

    def stop(self) -> None:
        """`run()` dongusunu baska bir thread'den durdurur (coklu kamera denetleyicisi)."""
        self._stop_requested.set()

    def close(self) -> None:
        """Bekleyen olay yazimlarini (snapshot + DB) tamamlar. Tekrar cagrilabilir."""
        self._event_writer.close()
        if self._last_frame_timestamp is not None:
            # Son durum (toplam kare, yazim hatasi) aralik beklenmeden kaydedilir.
            self._report_runtime_if_due(self._last_frame_timestamp, force=True)

    def apply_schedule_update(self, config: SafeSchoolConfig) -> None:
        """Yeniden yuklenen config'teki zil/teneffus saatlerini calisan
        dedektorlere uygular. Diger alanlar (esikler, bolgeler, model)
        yeniden baslatma gerektirir; dedektor durumu korunur."""
        crowd_bell_times, panic_bell_times = schedule_bell_times(config)
        for detector in self._detectors:
            if isinstance(detector, CrowdDetector):
                detector.set_bell_times(crowd_bell_times)
            elif isinstance(detector, PanicDetector):
                detector.set_bell_times(panic_bell_times)

    def process_frame(self, frame: Frame) -> list[Event]:
        if self._config_watcher is not None:
            reloaded = self._config_watcher.poll()
            if reloaded is not None:
                self.apply_schedule_update(reloaded)

        if self._first_frame_timestamp is None:
            self._first_frame_timestamp = frame.timestamp
        self._last_frame_timestamp = frame.timestamp
        self._frames_processed += 1

        # Sureler perf_counter ile olculur (Windows'ta monotonic ~15 ms cozunurluklu).
        inference_started = time.perf_counter()
        self._last_progress_monotonic = time.monotonic()
        observations = self._tracker.track(frame.image, frame.timestamp, frame.index)
        self._track_buffer.update(observations, now=frame.timestamp)

        candidates = self._candidate_orchestrator.analyze(
            FrameContext(
                image=frame.image,
                observations=observations,
                tracks=self._track_buffer.active_tracks(),
                camera_id=self._camera_id,
                timestamp=frame.timestamp,
                frame_index=frame.index,
            )
        )
        self._last_inference_ms = (time.perf_counter() - inference_started) * 1000.0

        new_events = self._alert_manager.process(candidates, now=frame.timestamp)
        for event in new_events:
            self._event_writer.submit(frame.image, event, created_at=time.time())
            self._last_event_persisted[event.event_key] = (
                frame.timestamp,
                event.severity,
                event.ended_at,
            )
            logger.info(
                "Yeni olay: %s (kamera=%s, onem=%s, track=%s)",
                event.event_type.value,
                event.camera_id,
                event.severity.value,
                event.track_ids,
            )

        new_event_keys = {event.event_key for event in new_events}
        for event in self._alert_manager.drain_persistence_updates():
            if event.event_key in new_event_keys:
                continue
            if self._should_persist_event_update(event, frame.timestamp):
                self._event_writer.update(event, updated_at=time.time())
            if event.ended_at is not None:
                # Biten olay bir daha guncellenmez; takip sozlugu buyumesin.
                self._last_event_persisted.pop(event.event_key, None)

        # Canli onizleme hook'u (snapshot'tan SONRA cagrilir; observer kareyi
        # kopyalayarak isaretler, ham frame.image degismez -- CLAUDE.md Bolum 3).
        if self._frame_observer is not None:
            self._frame_observer(frame, observations, new_events)
        finished = time.monotonic()
        if frame.captured_monotonic is not None:
            self._last_frame_latency_ms = (finished - frame.captured_monotonic) * 1000.0
        if self._load_governor is not None and self._load_governor.observe(
            (time.perf_counter() - inference_started) * 1000.0, frame.timestamp
        ):
            if self._load_governor.shedding:
                logger.warning(
                    "Kamera %s asiri yukte (isleme %.0f ms, oran %.2f): seyreklestirilebilir "
                    "moduller yavaslatildi; hayati moduller her karede calisiyor",
                    self._camera_id,
                    self._load_governor.processing_ms or 0.0,
                    self._load_governor.load_ratio or 0.0,
                )
            else:
                logger.info("Kamera %s yuku normale dondu; tum moduller her karede",
                            self._camera_id)
        self._last_progress_monotonic = finished
        self._report_runtime_if_due(frame.timestamp)
        return new_events

    def _should_persist_event_update(self, event: Event, now: float) -> bool:
        previous = self._last_event_persisted.get(event.event_key)
        if previous is None:
            self._last_event_persisted[event.event_key] = (now, event.severity, event.ended_at)
            return True
        last_at, last_severity, last_ended_at = previous
        immediate = event.severity != last_severity or event.ended_at != last_ended_at
        if immediate or now - last_at >= self._event_update_interval_s:
            self._last_event_persisted[event.event_key] = (now, event.severity, event.ended_at)
            return True
        return False

    def _report_runtime_if_due(self, now: float, force: bool = False) -> None:
        if (
            not force
            and self._last_runtime_report_at is not None
            and now - self._last_runtime_report_at < self._runtime_status_interval_s
        ):
            return
        self._last_runtime_report_at = now
        self._repository.upsert_runtime_status(
            RuntimeStatus(
                camera_id=self._camera_id,
                pipeline_run_id=self._pipeline_run_id,
                last_frame_at=self._last_frame_timestamp,
                frames_processed=self._frames_processed,
                dropped_frames=int(getattr(self._video_source, "dropped_frames", 0)),
                last_inference_ms=self._last_inference_ms,
                event_queue_depth=int(getattr(self._event_writer, "pending", 0)),
                event_write_failures=int(getattr(self._event_writer, "failures", 0)),
                last_frame_latency_ms=self._last_frame_latency_ms,
                load_shedding_active=self.load_shedding_active,
                processing_ms=(
                    self._load_governor.processing_ms
                    if self._load_governor is not None
                    else self._last_inference_ms
                ),
                updated_at=time.time(),
            )
        )


