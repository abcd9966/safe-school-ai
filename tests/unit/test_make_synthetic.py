from __future__ import annotations

import math

import pytest

from safeschool.analysis.geometry import bbox_aspect_ratio, torso_angle_degrees, vertical_drop_speed
from scripts.make_synthetic import (
    calm_pair_sequence,
    climbing_sequence,
    convergent_rush_sequence,
    crouching_sequence,
    crowd_sequence,
    fall_then_immobile_sequence,
    fight_sequence,
    herd_walking_sequence,
    panic_sequence,
    scattered_sequence,
    standing_sequence,
    walking_sequence,
)

MIN_CONF = 0.3


def test_standing_sequence_is_upright_and_narrow() -> None:
    obs_list = standing_sequence(duration_s=1.0)
    for obs in obs_list:
        assert torso_angle_degrees(obs, MIN_CONF) == pytest.approx(0.0, abs=1e-6)
        assert bbox_aspect_ratio(obs.bbox) < 1.0


def test_walking_sequence_stays_upright_while_moving() -> None:
    obs_list = walking_sequence(duration_s=1.0)
    xs = [obs.bbox.x1 for obs in obs_list]
    assert xs == sorted(xs)
    assert xs[-1] > xs[0]
    for obs in obs_list:
        assert torso_angle_degrees(obs, MIN_CONF) == pytest.approx(0.0, abs=1e-6)


def test_crouching_sequence_stays_upright_and_narrow() -> None:
    obs_list = crouching_sequence(duration_s=1.0)
    for obs in obs_list:
        assert torso_angle_degrees(obs, MIN_CONF) == pytest.approx(0.0, abs=1e-6)
        assert bbox_aspect_ratio(obs.bbox) < 1.0


def test_climbing_sequence_wrists_above_head_and_foot_rises() -> None:
    obs_list = climbing_sequence(duration_s=1.0, rise_px_s=80.0)
    first, last = obs_list[0], obs_list[-1]

    nose_y = first.keypoints[0].y
    left_wrist_y = first.keypoints[9].y
    right_wrist_y = first.keypoints[10].y
    assert left_wrist_y < nose_y
    assert right_wrist_y < nose_y

    # Ayak noktasi (bilek ortalamasi degil, ankle keypoint'leri) zamanla yukseliyor.
    first_ankle_y = (first.keypoints[15].y + first.keypoints[16].y) / 2
    last_ankle_y = (last.keypoints[15].y + last.keypoints[16].y) / 2
    assert last_ankle_y < first_ankle_y


def test_climbing_sequence_with_zero_rise_stays_at_same_height() -> None:
    obs_list = climbing_sequence(duration_s=1.0, rise_px_s=0.0)
    first_ankle_y = (obs_list[0].keypoints[15].y + obs_list[0].keypoints[16].y) / 2
    last_ankle_y = (obs_list[-1].keypoints[15].y + obs_list[-1].keypoints[16].y) / 2
    assert last_ankle_y == pytest.approx(first_ankle_y)


def test_fall_then_immobile_sequence_ends_flat_and_wide() -> None:
    obs_list = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=2.0
    )
    last = obs_list[-1]
    assert torso_angle_degrees(last, MIN_CONF) == pytest.approx(90.0, abs=1.0)
    assert bbox_aspect_ratio(last.bbox) > 1.0


def test_fall_then_immobile_sequence_has_fast_hip_drop_at_some_point() -> None:
    obs_list = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=2.0
    )
    max_speed = 0.0
    for prev, curr in zip(obs_list, obs_list[1:], strict=False):
        prev_hip_y = (prev.keypoints[11].y + prev.keypoints[12].y) / 2
        curr_hip_y = (curr.keypoints[11].y + curr.keypoints[12].y) / 2
        speed = vertical_drop_speed(
            prev_hip_y, prev.timestamp, curr_hip_y, curr.timestamp, curr.bbox.height
        )
        max_speed = max(max_speed, speed)
    assert max_speed > 1.2  # configs/default.yaml detectors.fall.hip_drop_speed


def test_fall_then_immobile_sequence_tail_is_still() -> None:
    obs_list = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=2.0
    )
    tail = obs_list[-10:]
    for prev, curr in zip(tail, tail[1:], strict=False):
        assert prev.bbox == curr.bbox
        assert prev.keypoints == curr.keypoints


def test_fight_sequence_pair_is_close_and_wrists_move_fast() -> None:
    sequences = fight_sequence(duration_s=1.0)
    track_a, track_b = sequences.keys()
    obs_a = sequences[track_a]
    obs_b = sequences[track_b]
    assert len(obs_a) == len(obs_b) > 0

    first_a, first_b = obs_a[0], obs_b[0]
    center_a = ((first_a.bbox.x1 + first_a.bbox.x2) / 2, (first_a.bbox.y1 + first_a.bbox.y2) / 2)
    center_b = ((first_b.bbox.x1 + first_b.bbox.x2) / 2, (first_b.bbox.y1 + first_b.bbox.y2) / 2)
    assert abs(center_a[0] - center_b[0]) < first_a.bbox.height  # yakin mesafe

    max_wrist_speed = 0.0
    for prev, curr in zip(obs_a, obs_a[1:], strict=False):
        speed = abs(
            vertical_drop_speed(
                prev.keypoints[9].x,
                prev.timestamp,
                curr.keypoints[9].x,
                curr.timestamp,
                curr.bbox.height,
            )
        )
        max_wrist_speed = max(max_wrist_speed, speed)
    assert max_wrist_speed > 2.5  # configs/default.yaml detectors.fight.wrist_speed


def test_calm_pair_sequence_wrists_are_still() -> None:
    sequences = calm_pair_sequence(duration_s=1.0)
    track_a = next(iter(sequences))
    obs_a = sequences[track_a]
    for prev, curr in zip(obs_a, obs_a[1:], strict=False):
        assert prev.keypoints[9] == curr.keypoints[9]


def test_crowd_sequence_ends_clustered() -> None:
    sequences = crowd_sequence(n_people=6, scattered_s=0.5, gather_s=0.5)
    last_points = [obs_list[-1].bbox for obs_list in sequences.values()]
    centers_x = [(b.x1 + b.x2) / 2 for b in last_points]
    spread = max(centers_x) - min(centers_x)
    assert spread < 150.0  # toplanma sonrasi dar bir alanda


def test_panic_sequence_speed_jumps_after_calm_phase() -> None:
    sequences = panic_sequence(n_people=4, calm_s=0.5, panic_s=0.5)
    track_id = next(iter(sequences))
    obs_list = sequences[track_id]

    calm_pair = obs_list[0], obs_list[1]
    panic_pair = obs_list[-2], obs_list[-1]

    calm_dist = abs(calm_pair[1].bbox.x1 - calm_pair[0].bbox.x1)
    panic_dist = abs(panic_pair[1].bbox.x1 - panic_pair[0].bbox.x1)
    assert calm_dist == pytest.approx(0.0, abs=1e-6)
    assert panic_dist > 1.0


def _foot_point(obs) -> tuple[float, float]:
    left_ankle, right_ankle = obs.keypoints[15], obs.keypoints[16]
    return ((left_ankle.x + right_ankle.x) / 2, (left_ankle.y + right_ankle.y) / 2)


def test_panic_sequence_people_move_away_from_shared_center() -> None:
    sequences = panic_sequence(n_people=4, center_x=320.0, center_y=240.0)
    for obs_list in sequences.values():
        first_foot = _foot_point(obs_list[0])
        last_foot = _foot_point(obs_list[-1])
        dist_first = math.hypot(first_foot[0] - 320.0, first_foot[1] - 240.0)
        dist_last = math.hypot(last_foot[0] - 320.0, last_foot[1] - 240.0)
        assert dist_last > dist_first


def test_convergent_rush_sequence_people_move_toward_shared_center() -> None:
    sequences = convergent_rush_sequence(n_people=4, center_x=320.0, center_y=240.0)
    for obs_list in sequences.values():
        first_foot = _foot_point(obs_list[0])
        last_foot = _foot_point(obs_list[-1])
        dist_first = math.hypot(first_foot[0] - 320.0, first_foot[1] - 240.0)
        dist_last = math.hypot(last_foot[0] - 320.0, last_foot[1] - 240.0)
        assert dist_last < dist_first


def test_herd_walking_sequence_has_constant_speed() -> None:
    obs_list = herd_walking_sequence(n_people=4)[1]
    first_gap = obs_list[1].bbox.x1 - obs_list[0].bbox.x1
    last_gap = obs_list[-1].bbox.x1 - obs_list[-2].bbox.x1
    assert first_gap == pytest.approx(last_gap)


def test_scattered_sequence_never_clusters() -> None:
    sequences = scattered_sequence(n_people=6, duration_s=0.5)
    first_points = [obs_list[0].bbox for obs_list in sequences.values()]
    centers_x = [(b.x1 + b.x2) / 2 for b in first_points]
    spread = max(centers_x) - min(centers_x)
    assert spread > 300.0
