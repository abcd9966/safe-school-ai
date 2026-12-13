from __future__ import annotations

import random

from safeschool.alerts.models import EventType
from safeschool.analysis.detectors.fall import FallDetector
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)
from scripts.make_synthetic import (
    _pose_keypoints,
    crouching_sequence,
    fall_then_immobile_sequence,
    standing_sequence,
    walking_sequence,
)

# configs/default.yaml detectors.fall
TORSO_ANGLE_DEG = 60.0
ASPECT_RATIO = 1.0
HIP_DROP_SPEED = 1.2
IMMOBILE_SECONDS = 10.0
KEYPOINT_CONF_THRESHOLD = 0.3


def _make_detector() -> FallDetector:
    return FallDetector(
        torso_angle_deg=TORSO_ANGLE_DEG,
        aspect_ratio=ASPECT_RATIO,
        hip_drop_speed=HIP_DROP_SPEED,
        immobile_seconds=IMMOBILE_SECONDS,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )


def _history_from(observations) -> TrackHistory:
    history = TrackHistory(track_id=observations[0].track_id)
    history.observations.extend(observations)
    return history


def _evaluate(observations: list) -> list:
    tracks = {observations[0].track_id: _history_from(observations)}
    now = observations[-1].timestamp
    return _make_detector().evaluate(tracks, camera_id="bahce_1", now=now)


def test_fall_then_immobile_produces_both_candidates() -> None:
    observations = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=12.0
    )
    candidates = _evaluate(observations)

    types = [c.event_type for c in candidates]
    assert EventType.FALL in types
    assert EventType.IMMOBILE in types


def test_fall_without_enough_immobile_time_only_produces_fall() -> None:
    observations = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=2.0
    )
    candidates = _evaluate(observations)

    types = [c.event_type for c in candidates]
    assert EventType.FALL in types
    assert EventType.IMMOBILE not in types


def test_standing_does_not_trigger_fall() -> None:
    observations = standing_sequence(duration_s=3.0)
    assert _evaluate(observations) == []


def test_walking_does_not_trigger_fall() -> None:
    observations = walking_sequence(duration_s=3.0)
    assert _evaluate(observations) == []


def test_crouching_does_not_trigger_fall() -> None:
    """CLAUDE.md ornegi: yere comelen veya oturan kisi FALL uretmemeli."""
    observations = crouching_sequence(duration_s=3.0)
    assert _evaluate(observations) == []


def test_single_observation_is_ignored() -> None:
    observations = standing_sequence(duration_s=0.1)[:1]
    assert _evaluate(observations) == []


def _custom_obs(
    timestamp: float,
    kp_dict: dict[str, tuple[float, float, float]],
    bbox: tuple[float, float, float, float],
    track_id: int = 1,
) -> PersonObservation:
    keypoints = tuple(
        Keypoint(*kp_dict.get(name, (0.0, 0.0, 0.0))) for name in COCO_KEYPOINT_NAMES
    )
    return PersonObservation(
        track_id=track_id,
        bbox=BoundingBox(*bbox),
        keypoints=keypoints,
        score=0.9,
        timestamp=timestamp,
        frame_index=0,
        frame_width=640,
        frame_height=480,
    )


def test_two_phase_delayed_fall_triggers_even_when_ground_speed_is_zero() -> None:
    """Gercek dusmede kalca hizi havadayken pik yapar, yere yatinca sifirlanir.
    Iki asamali pencere bu dusmeyi yine de yakalamalidir."""
    fps = 15.0
    dt = 1.0 / fps
    obs: list[PersonObservation] = []
    # 0.0 - 0.5s: ayakta (h=200, hip_y=200)
    for i in range(8):
        kp = _pose_keypoints("standing", 320.0, 300.0, 200.0)
        obs.append(_custom_obs(i * dt, kp, (290.0, 100.0, 350.0, 300.0)))

    # 0.53 - 0.93s: hizli dusus (hip_y 200 -> 280), govde 35 derece egik (henuz tam yatay degil)
    for step in range(1, 7):
        t = (7 + step) * dt
        hip_y = 200.0 + step * 13.0
        sh_y = hip_y - 45.0
        sh_x = 320.0 - 32.0  # ~35 deg aci
        kp = {
            "left_shoulder": (sh_x, sh_y, 0.9),
            "right_shoulder": (sh_x + 10.0, sh_y, 0.9),
            "left_hip": (315.0, hip_y, 0.9),
            "right_hip": (325.0, hip_y, 0.9),
            "left_ankle": (320.0, 300.0, 0.9),
            "right_ankle": (325.0, 300.0, 0.9),
        }
        obs.append(_custom_obs(t, kp, (280.0, sh_y - 20.0, 350.0, 300.0)))

    # 1.0 - 2.0s: yere tamamen yatmis, artik dikey hiz 0!
    for step in range(15):
        t = (14 + step) * dt
        kp = _pose_keypoints("lying", 320.0, 300.0, 200.0)
        obs.append(_custom_obs(t, kp, (200.0, 250.0, 440.0, 305.0)))

    types = [c.event_type for c in _evaluate(obs)]
    assert EventType.FALL in types


def test_toward_camera_fall_detected_by_height_collapse() -> None:
    """Kameraya dogru dusmede aspect ratio < 1 kalabilir; belirgin boy dususu +
    govde egilmesi FALL uretmelidir."""
    dt = 1.0 / 15.0
    obs: list[PersonObservation] = []
    for i in range(6):
        kp = _pose_keypoints("standing", 320.0, 300.0, 200.0)
        obs.append(_custom_obs(i * dt, kp, (290.0, 100.0, 350.0, 300.0)))

    # Kameraya dogru yerde: boy 200 -> 70 (oran 0.35 <= 0.5), dar bbox (55x70, aspect 0.78 < 1.0)
    # ama govde acisi ~45 derece ve kalca asagi inmis
    for step in range(4):
        t = (6 + step) * dt
        kp = {
            "left_shoulder": (300.0, 240.0, 0.9),
            "right_shoulder": (320.0, 240.0, 0.9),
            "left_hip": (325.0, 265.0, 0.9),
            "right_hip": (345.0, 265.0, 0.9),
            "left_ankle": (315.0, 295.0, 0.9),
            "right_ankle": (335.0, 295.0, 0.9),
        }
        obs.append(_custom_obs(t, kp, (295.0, 230.0, 350.0, 300.0)))

    types = [c.event_type for c in _evaluate(obs)]
    assert EventType.FALL in types


def test_single_side_occluded_fall_is_still_detected() -> None:
    obs = fall_then_immobile_sequence(fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=1.5)
    occluded: list[PersonObservation] = []
    right_shoulder_idx = COCO_KEYPOINT_NAMES.index("right_shoulder")
    right_hip_idx = COCO_KEYPOINT_NAMES.index("right_hip")
    for o in obs:
        kps = list(o.keypoints)
        kps[right_shoulder_idx] = Keypoint(0.0, 0.0, 0.0)
        kps[right_hip_idx] = Keypoint(0.0, 0.0, 0.0)
        occluded.append(
            PersonObservation(
                track_id=o.track_id,
                bbox=o.bbox,
                keypoints=tuple(kps),
                score=o.score,
                timestamp=o.timestamp,
                frame_index=o.frame_index,
                frame_width=o.frame_width,
                frame_height=o.frame_height,
            )
        )
    types = [c.event_type for c in _evaluate(occluded)]
    assert EventType.FALL in types


def test_immobile_tolerates_pose_jitter_and_single_frame_glitch() -> None:
    rng = random.Random(42)
    base = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=12.0
    )
    noisy: list[PersonObservation] = []
    lhip_idx = COCO_KEYPOINT_NAMES.index("left_hip")
    rhip_idx = COCO_KEYPOINT_NAMES.index("right_hip")

    for idx, o in enumerate(base):
        if o.timestamp >= 1.0:
            jitter = rng.uniform(-2.0, 2.0)
            if idx in (60, 120):
                jitter = 25.0  # tek karelik poz sicramasi
            kps = list(o.keypoints)
            for h_idx in (lhip_idx, rhip_idx):
                kp = kps[h_idx]
                kps[h_idx] = Keypoint(kp.x + jitter, kp.y + jitter * 0.5, kp.confidence)
            o = PersonObservation(
                track_id=o.track_id,
                bbox=o.bbox,
                keypoints=tuple(kps),
                score=o.score,
                timestamp=o.timestamp,
                frame_index=o.frame_index,
                frame_width=o.frame_width,
                frame_height=o.frame_height,
            )
        noisy.append(o)

    types = [c.event_type for c in _evaluate(noisy)]
    assert EventType.FALL in types
    assert EventType.IMMOBILE in types


def test_crawling_after_fall_does_not_trigger_immobile() -> None:
    base = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=12.0
    )
    crawling: list[PersonObservation] = []
    lhip_idx = COCO_KEYPOINT_NAMES.index("left_hip")
    rhip_idx = COCO_KEYPOINT_NAMES.index("right_hip")

    for o in base:
        if o.timestamp >= 1.5:
            shift = (o.timestamp - 1.5) * 30.0  # yerde surunme / hareket etme
            kps = list(o.keypoints)
            for h_idx in (lhip_idx, rhip_idx):
                kp = kps[h_idx]
                kps[h_idx] = Keypoint(kp.x + shift, kp.y, kp.confidence)
            o = PersonObservation(
                track_id=o.track_id,
                bbox=o.bbox,
                keypoints=tuple(kps),
                score=o.score,
                timestamp=o.timestamp,
                frame_index=o.frame_index,
                frame_width=o.frame_width,
                frame_height=o.frame_height,
            )
        crawling.append(o)

    types = [c.event_type for c in _evaluate(crawling)]
    assert EventType.FALL in types
    assert EventType.IMMOBILE not in types


def test_rapid_crouch_does_not_trigger_fall() -> None:
    dt = 1.0 / 15.0
    obs = []
    for i in range(6):
        kp = _pose_keypoints("standing", 320.0, 300.0, 200.0)
        obs.append(_custom_obs(i * dt, kp, (290.0, 100.0, 350.0, 300.0)))
    for step in range(1, 10):
        kp = _pose_keypoints("crouching", 320.0, 300.0, 200.0)
        obs.append(_custom_obs((5 + step) * dt, kp, (295.0, 175.0, 345.0, 300.0)))
    assert _evaluate(obs) == []


def test_slowly_lying_down_does_not_trigger_fall() -> None:
    dt = 1.0 / 15.0
    obs: list[PersonObservation] = []
    # 3.5 saniyede cok yavas yatma -> hip_drop_speed esiginin altinda kalmali
    total_steps = 52
    for i in range(total_steps):
        ratio = i / (total_steps - 1)
        hip_y = 200.0 + ratio * 85.0
        sh_y = 130.0 + ratio * 155.0
        sh_x = 320.0 - ratio * 80.0
        kp = {
            "left_shoulder": (sh_x, sh_y - 5.0, 0.9),
            "right_shoulder": (sh_x, sh_y + 5.0, 0.9),
            "left_hip": (320.0, hip_y - 5.0, 0.9),
            "right_hip": (320.0, hip_y + 5.0, 0.9),
        }
        if ratio < 0.7:
            bbox = (285.0, sh_y - 10.0, 355.0, 305.0)
        else:
            bbox = (210.0, 240.0, 420.0, 305.0)
        obs.append(_custom_obs(i * dt, kp, bbox))
    assert _evaluate(obs) == []
