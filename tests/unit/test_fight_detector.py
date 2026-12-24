from __future__ import annotations

from safeschool.alerts.models import Severity
from safeschool.analysis.detectors.fight import FightDetector
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)
from scripts.make_synthetic import _pose_keypoints, calm_pair_sequence, fight_sequence

# configs/default.yaml detectors.fight
PROXIMITY = 0.8
WRIST_SPEED = 2.5
MIN_DURATION_S = 1.5
WINDOW_S = 3.0
KEYPOINT_CONF_THRESHOLD = 0.3


def _tracks_from(sequences: dict[int, list]) -> dict[int, TrackHistory]:
    tracks = {}
    for track_id, obs_list in sequences.items():
        history = TrackHistory(track_id=track_id)
        history.observations.extend(obs_list)
        tracks[track_id] = history
    return tracks


def _make_detector() -> FightDetector:
    return FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=MIN_DURATION_S,
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )


def test_close_fast_wrists_sustained_triggers_fight() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    candidates = _make_detector().evaluate(tracks, camera_id="bahce_1", now=now)

    assert len(candidates) == 1
    assert candidates[0].event_type.value == "FIGHT"
    assert set(candidates[0].track_ids) == set(sequences.keys())


def test_calm_close_pair_does_not_trigger_fight() -> None:
    """Yakin mesafede ama sakin (sohbet/oyun benzeri) -> FIGHT uretmemeli."""
    sequences = calm_pair_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    assert _make_detector().evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_brief_fast_wrist_burst_below_min_duration_does_not_trigger() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=10.0,  # mevcut sentetik surenin cok uzerinde
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_far_apart_fast_wrists_do_not_trigger() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0, separation=5.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    assert _make_detector().evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_waving_away_from_calm_person_does_not_trigger_fight() -> None:
    """Yakin ama ortusmeyen iki kisiden biri digerinden ters yone/dikey el
    salladiginda (ornek: taksiye el kaldirma) FIGHT uretmemeli."""
    fps = 15.0
    dt = 1.0 / fps
    n_frames = 35
    seq_a: list[PersonObservation] = []
    seq_b: list[PersonObservation] = []
    for i in range(n_frames):
        t = i * dt
        # A solda (cx=200), B sagda (cx=310); distance=110/200=0.55 <= 0.8 ama kutular ayri
        kp_a = _pose_keypoints("standing", 200.0, 300.0, 200.0)
        dy = -60.0 if i % 2 == 0 else 60.0
        kp_a["left_wrist"] = (170.0, 140.0 + dy, 0.9)  # B'den uzak tarafta, dikey sallanma
        kps_a = tuple(Keypoint(*kp_a[name]) for name in COCO_KEYPOINT_NAMES)
        seq_a.append(
            PersonObservation(
                track_id=1,
                bbox=BoundingBox(160.0, 100.0, 225.0, 300.0),
                keypoints=kps_a,
                score=0.9,
                timestamp=t,
                frame_index=i,
                frame_width=640,
                frame_height=480,
            )
        )

        kp_b = _pose_keypoints("standing", 310.0, 300.0, 200.0)
        kps_b = tuple(Keypoint(*kp_b[name]) for name in COCO_KEYPOINT_NAMES)
        seq_b.append(
            PersonObservation(
                track_id=2,
                bbox=BoundingBox(285.0, 100.0, 335.0, 300.0),
                keypoints=kps_b,
                score=0.9,
                timestamp=t,
                frame_index=i,
                frame_width=640,
                frame_height=480,
            )
        )

    tracks = _tracks_from({1: seq_a, 2: seq_b})
    assert _make_detector().evaluate(tracks, camera_id="bahce_1", now=seq_a[-1].timestamp) == []


def test_directed_one_sided_punch_triggers_fight() -> None:
    """Tek tarafli bile olsa saldirganin bilegi hizla kurbanin govdesine
    dogru uzaniyorsa FIGHT uretmeli."""
    fps = 15.0
    dt = 1.0 / fps
    n_frames = 35
    seq_a: list[PersonObservation] = []
    seq_b: list[PersonObservation] = []
    for i in range(n_frames):
        t = i * dt
        kp_a = _pose_keypoints("standing", 210.0, 300.0, 200.0)
        # Sag bilek sabit B'ye (cx=300) dogru hizla uzanip geri cekiliyor
        punch_x = 295.0 if i % 2 == 1 else 210.0
        kp_a["right_wrist"] = (punch_x, 175.0, 0.9)
        kps_a = tuple(Keypoint(*kp_a[name]) for name in COCO_KEYPOINT_NAMES)
        seq_a.append(
            PersonObservation(
                track_id=1,
                bbox=BoundingBox(180.0, 100.0, 240.0, 300.0),
                keypoints=kps_a,
                score=0.9,
                timestamp=t,
                frame_index=i,
                frame_width=640,
                frame_height=480,
            )
        )

        kp_b = _pose_keypoints("standing", 300.0, 300.0, 200.0)
        kps_b = tuple(Keypoint(*kp_b[name]) for name in COCO_KEYPOINT_NAMES)
        seq_b.append(
            PersonObservation(
                track_id=2,
                bbox=BoundingBox(275.0, 100.0, 325.0, 300.0),
                keypoints=kps_b,
                score=0.9,
                timestamp=t,
                frame_index=i,
                frame_width=640,
                frame_height=480,
            )
        )

    tracks = _tracks_from({1: seq_a, 2: seq_b})
    candidates = _make_detector().evaluate(tracks, camera_id="bahce_1", now=seq_a[-1].timestamp)
    assert len(candidates) == 1
    assert candidates[0].severity == Severity.WARNING


def test_prolonged_fight_escalates_to_critical() -> None:
    sequences = fight_sequence(duration_s=6.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    candidates = _make_detector().evaluate(tracks, camera_id="bahce_1", now=now)
    assert len(candidates) == 1
    assert candidates[0].severity == Severity.CRITICAL


class _FakeVerifier:
    def __init__(self, prob: float) -> None:
        self._prob = prob

    def predict_fight_probability(self, obs_a, obs_b) -> float:  # noqa: ANN001 - test ikizi
        return self._prob


def test_verifier_suppresses_candidate_below_threshold() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=MIN_DURATION_S,
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
        verifier=_FakeVerifier(0.2),
        verifier_threshold=0.5,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_verifier_approves_candidate_and_records_probability() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=MIN_DURATION_S,
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
        verifier=_FakeVerifier(0.85),
        verifier_threshold=0.5,
    )
    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=now)
    assert len(candidates) == 1
    assert candidates[0].score == 0.85
    assert candidates[0].details["verifier_prob"] == 0.85


def test_split_track_of_one_person_is_not_a_pair_when_overlap_required() -> None:
    """Bir kisinin takibi bolunurse (A biter, hemen B baslar) iki parca yan yana
    iki kisi gibi gorunur; `require_overlapping_tracks` bunu eslestirmez."""
    sequences = fight_sequence(fps=15.0, duration_s=2.0)
    (id_a, obs_a), (id_b, obs_b) = list(sequences.items())[:2]
    cut = obs_a[len(obs_a) // 2].timestamp
    first = TrackHistory(track_id=id_a)
    first.observations.extend(o for o in obs_a if o.timestamp <= cut)
    second = TrackHistory(track_id=id_b)
    second.observations.extend(o for o in obs_b if o.timestamp > cut)
    tracks = {id_a: first, id_b: second}
    now = obs_b[-1].timestamp

    strict = FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=0.5,
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
        require_overlapping_tracks=True,
    )
    assert strict.evaluate(tracks, camera_id="bahce_1", now=now) == []
    lenient = FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=0.5,
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert lenient.evaluate(tracks, camera_id="bahce_1", now=now)  # varsayilan: eslesir
    # Gercek cift (araliklar kesisir) yine yakalanir.
    full = _tracks_from(sequences)
    assert strict.evaluate(full, camera_id="bahce_1", now=now)
