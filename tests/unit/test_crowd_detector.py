from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from safeschool.analysis.detectors.crowd import CrowdDetector
from safeschool.analysis.track_buffer import TrackHistory
from scripts.make_synthetic import _make_observation, crowd_sequence, scattered_sequence

# configs/default.yaml detectors.crowd
MIN_PEOPLE = 8
RADIUS = 1.5
RISE_WINDOW_S = 10.0
KEYPOINT_CONF_THRESHOLD = 0.3


def _tracks_from(sequences: dict[int, list]) -> dict[int, TrackHistory]:
    tracks = {}
    for track_id, obs_list in sequences.items():
        history = TrackHistory(track_id=track_id)
        history.observations.extend(obs_list)
        tracks[track_id] = history
    return tracks


def test_sudden_gathering_triggers_crowd() -> None:
    sequences = crowd_sequence(n_people=8, fps=15.0, scattered_s=3.0, gather_s=1.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=now)

    assert len(candidates) == 1
    assert candidates[0].event_type.value == "CROWD"
    assert len(candidates[0].track_ids) == MIN_PEOPLE


def test_crowd_candidate_repeats_across_ticks_then_stops() -> None:
    """alerts/manager.py'nin (Faz 4) k-of-n dogrulamasi icin, aday tek bir
    anlik 'darbe' degil, yukselis pencereden cikana kadar her degerlendirmede
    tekrar uretilmeli."""
    sequences = crowd_sequence(n_people=8, fps=15.0, scattered_s=3.0, gather_s=1.0)
    end = max(obs_list[-1].timestamp for obs_list in sequences.values())
    # Kalabalik dagilmadan durmaya devam eder: her kisi son konumunda gorulmeye devam eder.
    for obs_list in sequences.values():
        last = obs_list[-1]
        obs_list.extend(replace(last, timestamp=end + k / 15.0) for k in range(1, 46))
    tracks = _tracks_from(sequences)

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=2.0,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )

    just_after_rise = detector.evaluate(tracks, camera_id="bahce_1", now=end)
    assert len(just_after_rise) == 1

    still_within_window = detector.evaluate(tracks, camera_id="bahce_1", now=end + 1.0)
    assert len(still_within_window) == 1

    after_window_passed = detector.evaluate(tracks, camera_id="bahce_1", now=end + 3.0)
    assert after_window_passed == []


def test_scattered_people_never_trigger_crowd() -> None:
    sequences = scattered_sequence(n_people=8, fps=15.0, duration_s=4.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_sustained_crowd_does_not_retrigger() -> None:
    # Hem 'now' hem 'now - rise_window_s' zaten toplanmis durumda ->
    # ani bir artis yok, tekrar tetiklenmemeli.
    sequences = crowd_sequence(n_people=8, fps=15.0, scattered_s=0.2, gather_s=3.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=0.5,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_too_few_people_never_trigger_crowd() -> None:
    sequences = crowd_sequence(n_people=3, fps=15.0, scattered_s=3.0, gather_s=1.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_single_file_queue_does_not_trigger_crowd() -> None:
    """Kantin sirasi gibi tek duz cizgide dizilmis 8 kisi (zincirlenme)
    yogunluk kosulunu saglamadigi icin CROWD uretmemeli."""
    fps = 10.0
    dt = 1.0 / fps
    height = 150.0
    sequences: dict[int, list] = {}
    for idx in range(8):
        tid = idx + 1
        x = 50.0 + idx * 140.0  # komsu mesafesi ~0.93 <= 1.5, ancak max derece 2 (< 3)
        sequences[tid] = [
            _make_observation(tid, "standing", x, 300.0, height, timestamp=i * dt, frame_index=i)
            for i in range(10)
        ]

    tracks = _tracks_from(sequences)
    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
        min_neighbors=3,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=0.9) == []


def test_compact_2x4_gathering_triggers_crowd() -> None:
    """2x4 kompakt kume olusumu cekirdek komsu kosulunu saglar ve CROWD uretir."""
    fps = 10.0
    dt = 1.0 / fps
    height = 150.0
    sequences: dict[int, list] = {i: [] for i in range(1, 9)}
    for person in range(8):
        tid = person + 1
        scattered_x = 40.0 + person * 260.0  # t=0: daginik (> 1.5 * height)
        row, col = divmod(person, 4)
        gathered_x = 250.0 + col * 60.0
        gathered_y = 260.0 + row * 60.0
        for i in range(20):
            t = i * dt
            x = scattered_x if i < 10 else gathered_x
            y = 300.0 if i < 10 else gathered_y
            sequences[tid].append(_make_observation(tid, "standing", x, y, height, t, i))

    tracks = _tracks_from(sequences)
    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
        min_neighbors=3,
    )
    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=1.9)
    assert len(candidates) == 1
    assert candidates[0].event_type.value == "CROWD"


def test_bell_time_raises_crowd_threshold() -> None:
    bell_now = datetime(2026, 1, 7, 10, 0, 10).timestamp()
    bell_window = "09:55-10:05"

    def _shift_sequences(n_people: int) -> dict[int, list]:
        raw = crowd_sequence(n_people=n_people, fps=10.0, scattered_s=2.0, gather_s=1.0)
        offset = bell_now - 3.0
        return {
            tid: [replace(o, timestamp=offset + o.timestamp) for o in obs_list]
            for tid, obs_list in raw.items()
        }

    detector = CrowdDetector(
        min_people=8,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
        bell_times=[bell_window],
        bell_time_people_multiplier=1.5,  # ceil(8 * 1.5) = 12
    )

    tracks_8 = _tracks_from(_shift_sequences(8))
    now_8 = max(h.last.timestamp for h in tracks_8.values())
    assert detector.evaluate(tracks_8, camera_id="bahce_1", now=now_8) == []

    tracks_12 = _tracks_from(_shift_sequences(12))
    now_12 = max(h.last.timestamp for h in tracks_12.values())
    candidates = detector.evaluate(tracks_12, camera_id="bahce_1", now=now_12)
    assert len(candidates) == 1


def test_incremental_history_cache_tracks_rise_and_decay() -> None:
    """Canli akistaki ardisik kare cagrilarinda artimli onbellek yukselisi
    yakalamali ve `rise_window_s` dolunca durmalidir."""
    sequences = crowd_sequence(n_people=8, fps=10.0, scattered_s=1.5, gather_s=1.0)
    full_tracks = _tracks_from(sequences)
    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=1.0,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )

    timestamps = sorted({o.timestamp for obs_list in sequences.values() for o in obs_list})
    detected_times: list[float] = []
    for t in timestamps:
        window_tracks = {}
        for tid, hist in full_tracks.items():
            sub = TrackHistory(track_id=tid)
            sub.observations.extend(o for o in hist.observations if o.timestamp <= t)
            window_tracks[tid] = sub
        if detector.evaluate(window_tracks, camera_id="bahce_1", now=t):
            detected_times.append(t)

    assert len(detected_times) >= 1
    # rise_window_s (1.0s) tamamen gectikten sonra surekli kalabalik durmalidir
    after_window = timestamps[-1] + 2.0
    assert detector.evaluate(full_tracks, camera_id="bahce_1", now=after_window) == []


def test_ended_tracks_are_not_counted_as_present() -> None:
    """Kaybolan track'in tampondaki son gozlemi 'hayalet kisi' sayilmaz."""
    sequences = crowd_sequence(n_people=8, fps=15.0, scattered_s=3.0, gather_s=1.0)
    end = max(obs_list[-1].timestamp for obs_list in sequences.values())
    tracks = _tracks_from(sequences)
    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
        max_observation_gap_s=0.5,
    )
    # Tum track'ler 'end' aninda bitti; 2 sn sonra kimse orada degil.
    assert detector.evaluate(tracks, camera_id="bahce_1", now=end + 2.0) == []
