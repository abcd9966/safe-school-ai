from __future__ import annotations

import pytest

from safeschool.analysis.geometry import (
    bbox_aspect_ratio,
    bbox_iou,
    foot_point,
    keypoint_midpoint,
    normalize_point,
    normalized_distance,
    normalized_speed,
    point_in_bbox,
    point_in_polygon,
    torso_angle_degrees,
    vertical_drop_speed,
)
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)

MIN_CONF = 0.3


def _make_observation(
    keypoints: dict[str, tuple[float, float, float]] | None = None,
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 20.0, 60.0),
    timestamp: float = 0.0,
) -> PersonObservation:
    overrides = keypoints or {}
    kps = tuple(
        Keypoint(*overrides.get(name, (0.0, 0.0, 0.0))) for name in COCO_KEYPOINT_NAMES
    )
    x1, y1, x2, y2 = bbox
    return PersonObservation(
        track_id=1,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        keypoints=kps,
        score=0.9,
        timestamp=timestamp,
        frame_index=0,
        frame_width=100,
        frame_height=100,
    )


def test_keypoint_midpoint_returns_average_when_confident() -> None:
    obs = _make_observation({"left_hip": (10.0, 20.0, 1.0), "right_hip": (20.0, 20.0, 1.0)})
    assert keypoint_midpoint(obs, "left_hip", "right_hip", MIN_CONF) == (15.0, 20.0)


def test_keypoint_midpoint_returns_none_when_unconfident() -> None:
    obs = _make_observation({"left_hip": (10.0, 20.0, 0.0), "right_hip": (20.0, 20.0, 1.0)})
    assert keypoint_midpoint(obs, "left_hip", "right_hip", MIN_CONF) is None


def test_foot_point_prefers_ankle_midpoint() -> None:
    obs = _make_observation(
        {"left_ankle": (8.0, 58.0, 1.0), "right_ankle": (12.0, 58.0, 1.0)},
        bbox=(0.0, 0.0, 20.0, 60.0),
    )
    assert foot_point(obs, MIN_CONF) == (10.0, 58.0)


def test_foot_point_falls_back_to_bbox_bottom_when_ankles_unconfident() -> None:
    obs = _make_observation(bbox=(0.0, 0.0, 20.0, 60.0))
    assert foot_point(obs, MIN_CONF) == (10.0, 60.0)


def test_foot_point_uses_single_confident_ankle() -> None:
    obs = _make_observation({"left_ankle": (8.0, 58.0, 1.0), "right_ankle": (12.0, 58.0, 0.0)})
    assert foot_point(obs, MIN_CONF) == (8.0, 58.0)


def test_torso_angle_near_zero_when_upright() -> None:
    obs = _make_observation(
        {
            "left_shoulder": (10.0, 10.0, 1.0),
            "right_shoulder": (10.0, 10.0, 1.0),
            "left_hip": (10.0, 30.0, 1.0),
            "right_hip": (10.0, 30.0, 1.0),
        }
    )
    angle = torso_angle_degrees(obs, MIN_CONF)
    assert angle == pytest.approx(0.0)


def test_torso_angle_near_ninety_when_lying_flat() -> None:
    obs = _make_observation(
        {
            "left_shoulder": (10.0, 20.0, 1.0),
            "right_shoulder": (10.0, 20.0, 1.0),
            "left_hip": (30.0, 20.0, 1.0),
            "right_hip": (30.0, 20.0, 1.0),
        }
    )
    angle = torso_angle_degrees(obs, MIN_CONF)
    assert angle == pytest.approx(90.0)


def test_torso_angle_none_when_keypoints_unconfident() -> None:
    obs = _make_observation({"left_shoulder": (0.0, 0.0, 0.0)})
    assert torso_angle_degrees(obs, MIN_CONF) is None


def test_bbox_aspect_ratio() -> None:
    obs = _make_observation(bbox=(0.0, 0.0, 20.0, 40.0))
    assert bbox_aspect_ratio(obs.bbox) == pytest.approx(0.5)

    obs_wide = _make_observation(bbox=(0.0, 0.0, 60.0, 20.0))
    assert bbox_aspect_ratio(obs_wide.bbox) == pytest.approx(3.0)


def test_normalize_point() -> None:
    assert normalize_point((50.0, 25.0), frame_width=100, frame_height=50) == (0.5, 0.5)


def test_point_in_polygon_inside_and_outside() -> None:
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert point_in_polygon((5.0, 5.0), square) is True
    assert point_in_polygon((15.0, 5.0), square) is False
    assert point_in_polygon((-1.0, 5.0), square) is False


def test_normalized_distance_scales_by_bbox_height() -> None:
    assert normalized_distance((0.0, 0.0), (0.0, 10.0), bbox_height=20.0) == pytest.approx(0.5)


def test_normalized_speed_zero_when_no_time_elapsed() -> None:
    assert normalized_speed((0.0, 0.0), 1.0, (0.0, 10.0), 1.0, bbox_height=20.0) == 0.0


def test_normalized_speed_positive_for_forward_time() -> None:
    speed = normalized_speed((0.0, 0.0), 0.0, (0.0, 10.0), 2.0, bbox_height=20.0)
    assert speed == pytest.approx(0.25)  # (10/20) / 2s


def test_vertical_drop_speed_sign_matches_direction() -> None:
    down = vertical_drop_speed(0.0, 0.0, 10.0, 1.0, bbox_height=20.0)
    up = vertical_drop_speed(10.0, 0.0, 0.0, 1.0, bbox_height=20.0)
    assert down == pytest.approx(0.5)
    assert up == pytest.approx(-0.5)


def test_vertical_drop_speed_zero_when_no_time_elapsed() -> None:
    assert vertical_drop_speed(0.0, 1.0, 10.0, 1.0, bbox_height=20.0) == 0.0


def test_keypoint_midpoint_allow_single_falls_back_when_one_side_confident() -> None:
    obs = _make_observation({"left_hip": (10.0, 20.0, 0.0), "right_hip": (24.0, 22.0, 0.9)})
    assert keypoint_midpoint(obs, "left_hip", "right_hip", MIN_CONF, allow_single=True) == (
        24.0,
        22.0,
    )
    both_missing = _make_observation(
        {"left_hip": (10.0, 20.0, 0.1), "right_hip": (24.0, 22.0, 0.1)}
    )
    res = keypoint_midpoint(both_missing, "left_hip", "right_hip", MIN_CONF, allow_single=True)
    assert res is None


def test_torso_angle_handles_single_side_occlusion() -> None:
    obs = _make_observation(
        {
            "left_shoulder": (10.0, 20.0, 0.9),
            "right_shoulder": (0.0, 0.0, 0.0),
            "left_hip": (30.0, 20.0, 0.9),
            "right_hip": (0.0, 0.0, 0.0),
        }
    )
    assert torso_angle_degrees(obs, MIN_CONF) == pytest.approx(90.0)


def test_bbox_iou_and_point_in_bbox() -> None:
    a = BoundingBox(0.0, 0.0, 10.0, 10.0)
    b = BoundingBox(5.0, 0.0, 15.0, 10.0)
    disjoint = BoundingBox(20.0, 20.0, 30.0, 30.0)

    assert bbox_iou(a, a) == pytest.approx(1.0)
    assert bbox_iou(a, disjoint) == 0.0
    assert bbox_iou(a, b) == pytest.approx(50.0 / 150.0)
    assert point_in_bbox((5.0, 5.0), a) is True
    assert point_in_bbox((11.0, 5.0), a) is False
    assert point_in_bbox((11.0, 5.0), a, margin=2.0) is True
