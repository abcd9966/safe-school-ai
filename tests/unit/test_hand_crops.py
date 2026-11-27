from __future__ import annotations

import numpy as np

from safeschool.vision.hand_crops import extract_hand_crops
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)

FRAME = np.zeros((200, 200, 3), dtype=np.uint8)
MIN_CONF = 0.3


def _make_observation(
    left_wrist: tuple[float, float, float] = (0.0, 0.0, 0.0),
    right_wrist: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bbox_height: float = 100.0,
) -> PersonObservation:
    kps = [Keypoint(0.0, 0.0, 0.0) for _ in COCO_KEYPOINT_NAMES]
    kps[COCO_KEYPOINT_NAMES.index("left_wrist")] = Keypoint(*left_wrist)
    kps[COCO_KEYPOINT_NAMES.index("right_wrist")] = Keypoint(*right_wrist)
    return PersonObservation(
        track_id=1,
        bbox=BoundingBox(x1=50.0, y1=50.0, x2=100.0, y2=50.0 + bbox_height),
        keypoints=tuple(kps),
        score=0.9,
        timestamp=0.0,
        frame_index=0,
        frame_width=FRAME.shape[1],
        frame_height=FRAME.shape[0],
    )


def test_both_wrists_confident_returns_two_crops() -> None:
    obs = _make_observation(left_wrist=(80.0, 80.0, 0.9), right_wrist=(120.0, 80.0, 0.9))
    crops = extract_hand_crops(obs, FRAME, crop_size_ratio=0.3, min_confidence=MIN_CONF)

    assert len(crops) == 2
    sides = {c.side for c in crops}
    assert sides == {"left", "right"}


def test_unconfident_wrist_is_skipped() -> None:
    obs = _make_observation(left_wrist=(80.0, 80.0, 0.9), right_wrist=(120.0, 80.0, 0.1))
    crops = extract_hand_crops(obs, FRAME, crop_size_ratio=0.3, min_confidence=MIN_CONF)

    assert len(crops) == 1
    assert crops[0].side == "left"


def test_no_confident_wrists_returns_empty_list() -> None:
    obs = _make_observation()
    crops = extract_hand_crops(obs, FRAME, crop_size_ratio=0.3, min_confidence=MIN_CONF)
    assert crops == []


def test_crop_size_scales_with_bbox_height() -> None:
    obs = _make_observation(left_wrist=(100.0, 100.0, 0.9), bbox_height=100.0)
    crops = extract_hand_crops(obs, FRAME, crop_size_ratio=0.4, min_confidence=MIN_CONF)

    assert len(crops) == 1
    assert crops[0].size == 40  # 100 * 0.4


def test_crop_image_shape_matches_requested_size_away_from_edges() -> None:
    obs = _make_observation(left_wrist=(100.0, 100.0, 0.9), bbox_height=100.0)
    crops = extract_hand_crops(obs, FRAME, crop_size_ratio=0.4, min_confidence=MIN_CONF)

    crop = crops[0]
    assert crop.image.shape[0] == crop.size
    assert crop.image.shape[1] == crop.size


def test_crop_near_frame_edge_is_clipped_not_errored() -> None:
    obs = _make_observation(left_wrist=(2.0, 2.0, 0.9), bbox_height=100.0)
    crops = extract_hand_crops(obs, FRAME, crop_size_ratio=0.4, min_confidence=MIN_CONF)

    assert len(crops) == 1
    crop = crops[0]
    assert crop.image.shape[0] > 0
    assert crop.image.shape[1] > 0
    assert crop.image.shape[0] <= crop.size
    assert crop.image.shape[1] <= crop.size
