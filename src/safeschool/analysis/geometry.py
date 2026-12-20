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
    observation: PersonObservation,
    name_a: str,
    name_b: str,
    min_confidence: float,
    *,
    allow_single: bool = False,
) -> Point | None:
    """Iki keypoint'in orta noktasini dondurur.

    `allow_single=False` iken biri guvensizse None doner; `allow_single=True`
    iken tek taraf gorunurse o noktaya duser (yan profilden okluzyon icin).
    """
    a = observation.keypoints[_KEYPOINT_INDEX[name_a]]
    b = observation.keypoints[_KEYPOINT_INDEX[name_b]]
    a_ok = a.confidence >= min_confidence
    b_ok = b.confidence >= min_confidence
    if a_ok and b_ok:
        return ((a.x + b.x) / 2, (a.y + b.y) / 2)
    if allow_single:
        if a_ok:
            return (a.x, a.y)
        if b_ok:
            return (b.x, b.y)
    return None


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

    Ayakta: ~0 derece. Yatay (dusme): ~90 derece. Omuz ve kalcanin en az birer
    taraflari guvenliyse hesaplanir, yoksa None.
    """
    shoulder_mid = keypoint_midpoint(
        observation, "left_shoulder", "right_shoulder", min_confidence, allow_single=True
    )
    hip_mid = keypoint_midpoint(
        observation, "left_hip", "right_hip", min_confidence, allow_single=True
    )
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


def bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Iki sinirlayici kutunun kesişim/birlesim (IoU) orani [0.0, 1.0]."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, a.width) * max(0.0, a.height)
    area_b = max(0.0, b.width) * max(0.0, b.height)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def point_in_bbox(point: Point, bbox: BoundingBox, margin: float = 0.0) -> bool:
    """Nokta, verilen bbox (+opsiyonel piksel payi) icinde mi?"""
    return (bbox.x1 - margin) <= point[0] <= (bbox.x2 + margin) and (
        bbox.y1 - margin
    ) <= point[1] <= (bbox.y2 + margin)


def joint_angle_degrees(
    observation: PersonObservation,
    name_a: str,
    name_joint: str,
    name_c: str,
    min_confidence: float,
) -> float | None:
    """`name_joint` noktasindaki a-joint-c acisi (derece, 0-180). Uc keypoint'ten
    biri guvensizse veya kol uzunlugu sifirsa None."""
    a = observation.keypoints[_KEYPOINT_INDEX[name_a]]
    j = observation.keypoints[_KEYPOINT_INDEX[name_joint]]
    c = observation.keypoints[_KEYPOINT_INDEX[name_c]]
    if min(a.confidence, j.confidence, c.confidence) < min_confidence:
        return None
    v1 = (a.x - j.x, a.y - j.y)
    v2 = (c.x - j.x, c.y - j.y)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return None
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))
