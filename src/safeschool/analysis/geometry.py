"""Govde acisi, normalize mesafe/hiz, nokta-poligon testi, ayak noktasi.

CLAUDE.md Bolum 8: mesafe ve hiz esikleri piksel degil, kisinin bbox
yuksekligine gore normalize edilir. Bu modul yalnizca `PersonObservation`
uzerinde calisir, kareye (piksellere) erismez.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from safeschool.vision.pose_detector import COCO_KEYPOINT_NAMES, BoundingBox, PersonObservation

Point = tuple[float, float]

_KEYPOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(COCO_KEYPOINT_NAMES)}


def keypoint_midpoint(
    observation: PersonObservation, name_a: str, name_b: str, min_confidence: float
) -> Point | None:
    """Iki keypoint'in orta noktasini dondurur; biri guvensizse None."""
    a = observation.keypoints[_KEYPOINT_INDEX[name_a]]
    b = observation.keypoints[_KEYPOINT_INDEX[name_b]]
    if a.confidence < min_confidence or b.confidence < min_confidence:
        return None
    return ((a.x + b.x) / 2, (a.y + b.y) / 2)


def foot_point(observation: PersonObservation, min_confidence: float) -> Point:
    """Ayak noktasi: bilek keypoint'leri guvenilirse onlarin ortasi, degilse
    bbox'in alt-orta noktasi (yedek kural)."""
    left = observation.keypoints[_KEYPOINT_INDEX["left_ankle"]]
    right = observation.keypoints[_KEYPOINT_INDEX["right_ankle"]]
    left_ok = left.confidence >= min_confidence
    right_ok = right.confidence >= min_confidence

    if left_ok and right_ok:
        return ((left.x + right.x) / 2, (left.y + right.y) / 2)
    if left_ok:
        return (left.x, left.y)
    if right_ok:
        return (right.x, right.y)

    bbox = observation.bbox
    return ((bbox.x1 + bbox.x2) / 2, bbox.y2)


def torso_angle_degrees(observation: PersonObservation, min_confidence: float) -> float | None:
    """Omuz-kalca vektorunun dusey eksenle yaptigi aci (derece).

    Ayakta: ~0 derece. Yatay (dusme): ~90 derece. Keypoint'ler guvensizse None.
    """
    shoulder_mid = keypoint_midpoint(observation, "left_shoulder", "right_shoulder", min_confidence)
    hip_mid = keypoint_midpoint(observation, "left_hip", "right_hip", min_confidence)
    if shoulder_mid is None or hip_mid is None:
        return None

    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def bbox_aspect_ratio(bbox: BoundingBox) -> float:
    """Genislik / yukseklik. Ayakta dar (<1), yatarken genis (>1) olur."""
    return bbox.width / bbox.height


def normalize_point(point: Point, frame_width: int, frame_height: int) -> Point:
    """Piksel koordinatini [0,1] araligina cevirir (bolge poligonlariyla
    aynı koordinat uzayi icin, CLAUDE.md Bolum 8)."""
    return (point[0] / frame_width, point[1] / frame_height)


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Standart cift-tek (ray casting) algoritmasiyla nokta-poligon testi."""
    x, y = point
    inside = False
    n = len(polygon)
    x1, y1 = polygon[0]
    for i in range(1, n + 1):
        x2, y2 = polygon[i % n]
        if (y < y1) != (y < y2) and y1 != y2:
            x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_intersect:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def normalized_distance(p1: Point, p2: Point, bbox_height: float) -> float:
    """Iki nokta arasi oklid mesafesi, bbox yuksekligine bolunerek normalize edilir."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / bbox_height


def normalized_speed(p1: Point, t1: float, p2: Point, t2: float, bbox_height: float) -> float:
    """Normalize mesafe / gecen sure (saniyedeki bbox-yuksekligi birimi)."""
    dt = t2 - t1
    if dt <= 0:
        return 0.0
    return normalized_distance(p1, p2, bbox_height) / dt


def vertical_drop_speed(y1: float, t1: float, y2: float, t2: float, bbox_height: float) -> float:
    """Dusey hiz, bbox yuksekligine normalize; pozitif = asagi (dusme) yonu."""
    dt = t2 - t1
    if dt <= 0:
        return 0.0
    return ((y2 - y1) / bbox_height) / dt
