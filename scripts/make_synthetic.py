"""Olay dedektorlerini sentetik keypoint dizileriyle test etmek icin uretici.

Ayakta durma, yurume, cokme/oturma (FALL icin negatif), dusme + ardindan
hareketsiz kalma (FALL/IMMOBILE), iki kisinin itismesi (FIGHT) ve ani
kalabalik olusumu (CROWD) senaryolarini `PersonObservation` dizileri olarak
uretir. Gercek bir kamera/model gerektirmez; dedektor birim testleri
(`tests/unit/test_*_detector.py`) bu fonksiyonlari dogrudan kullanir.
"""

from __future__ import annotations

import argparse
import math
from typing import Literal

from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)

DEFAULT_FRAME_WIDTH = 640
DEFAULT_FRAME_HEIGHT = 480

Pose = Literal["standing", "crouching", "lying"]


def _pose_keypoints(
    pose: Pose, center_x: float, foot_y: float, height: float
) -> dict[str, tuple[float, float, float]]:
    """Verilen poz icin COCO-17 keypoint sablonu; ayak noktasi (center_x, foot_y)."""
    if pose == "lying":
        # Govde yatay: omuz ve kalca ayni y'de, x ekseni boyunca uzanir.
        axis_y = foot_y - height * 0.15
        return {
            "nose": (center_x - height * 0.55, axis_y, 0.9),
            "left_eye": (center_x - height * 0.52, axis_y - height * 0.02, 0.85),
            "right_eye": (center_x - height * 0.52, axis_y + height * 0.02, 0.85),
            "left_ear": (center_x - height * 0.50, axis_y - height * 0.03, 0.7),
            "right_ear": (center_x - height * 0.50, axis_y + height * 0.03, 0.7),
            "left_shoulder": (center_x - height * 0.40, axis_y - height * 0.04, 0.9),
            "right_shoulder": (center_x - height * 0.40, axis_y + height * 0.04, 0.9),
            "left_elbow": (center_x - height * 0.25, axis_y - height * 0.05, 0.8),
            "right_elbow": (center_x - height * 0.25, axis_y + height * 0.05, 0.8),
            "left_wrist": (center_x - height * 0.10, axis_y - height * 0.05, 0.8),
            "right_wrist": (center_x - height * 0.10, axis_y + height * 0.05, 0.8),
            "left_hip": (center_x + height * 0.05, axis_y - height * 0.04, 0.9),
            "right_hip": (center_x + height * 0.05, axis_y + height * 0.04, 0.9),
            "left_knee": (center_x + height * 0.30, axis_y - height * 0.03, 0.85),
            "right_knee": (center_x + height * 0.30, axis_y + height * 0.03, 0.85),
            "left_ankle": (center_x + height * 0.55, axis_y - height * 0.02, 0.85),
            "right_ankle": (center_x + height * 0.55, axis_y + height * 0.02, 0.85),
        }

    # "standing" ve "crouching": govde dik, sadece yukseklik (dolayisiyla
    # kalca/diz konumlari) farkli. Cokme/oturmada govde dik kalir, bu yuzden
    # FALL'in govde-acisi kosulunu tetiklemez (negatif test senaryosu).
    effective_height = height if pose == "standing" else height * 0.62
    top = foot_y - effective_height
    return {
        "nose": (center_x, top + 0.07 * effective_height, 0.9),
        "left_eye": (center_x - 0.02 * effective_height, top + 0.06 * effective_height, 0.9),
        "right_eye": (center_x + 0.02 * effective_height, top + 0.06 * effective_height, 0.9),
        "left_ear": (center_x - 0.04 * effective_height, top + 0.07 * effective_height, 0.8),
        "right_ear": (center_x + 0.04 * effective_height, top + 0.07 * effective_height, 0.8),
        "left_shoulder": (center_x - 0.08 * effective_height, top + 0.18 * effective_height, 0.9),
        "right_shoulder": (center_x + 0.08 * effective_height, top + 0.18 * effective_height, 0.9),
        "left_elbow": (center_x - 0.10 * effective_height, top + 0.35 * effective_height, 0.8),
        "right_elbow": (center_x + 0.10 * effective_height, top + 0.35 * effective_height, 0.8),
        "left_wrist": (center_x - 0.10 * effective_height, top + 0.50 * effective_height, 0.8),
        "right_wrist": (center_x + 0.10 * effective_height, top + 0.50 * effective_height, 0.8),
        "left_hip": (center_x - 0.06 * effective_height, top + 0.52 * effective_height, 0.9),
        "right_hip": (center_x + 0.06 * effective_height, top + 0.52 * effective_height, 0.9),
        "left_knee": (center_x - 0.06 * effective_height, top + 0.75 * effective_height, 0.85),
        "right_knee": (center_x + 0.06 * effective_height, top + 0.75 * effective_height, 0.85),
        "left_ankle": (center_x - 0.06 * effective_height, foot_y, 0.85),
        "right_ankle": (center_x + 0.06 * effective_height, foot_y, 0.85),
    }


def _bbox_from_keypoints(
    keypoints: dict[str, tuple[float, float, float]], pad: float
) -> BoundingBox:
    xs = [x for x, _, _ in keypoints.values()]
    ys = [y for _, y, _ in keypoints.values()]
    return BoundingBox(
        x1=min(xs) - pad, y1=min(ys) - pad, x2=max(xs) + pad, y2=max(ys) + pad
    )


def _make_observation(
    track_id: int,
    pose: Pose,
    center_x: float,
    foot_y: float,
    height: float,
    timestamp: float,
    frame_index: int,
    frame_width: int = DEFAULT_FRAME_WIDTH,
    frame_height: int = DEFAULT_FRAME_HEIGHT,
) -> PersonObservation:
    kp_dict = _pose_keypoints(pose, center_x, foot_y, height)
    keypoints = tuple(Keypoint(*kp_dict[name]) for name in COCO_KEYPOINT_NAMES)
    bbox = _bbox_from_keypoints(kp_dict, pad=height * 0.05)
    return PersonObservation(
        track_id=track_id,
        bbox=bbox,
        keypoints=keypoints,
        score=0.9,
        timestamp=timestamp,
        frame_index=frame_index,
        frame_width=frame_width,
        frame_height=frame_height,
    )


def standing_sequence(
    track_id: int = 1,
    duration_s: float = 3.0,
    fps: float = 15.0,
    center_x: float = 320.0,
    foot_y: float = 300.0,
    height: float = 200.0,
) -> list[PersonObservation]:
    """Sabit yerde, sadece hafif durus titremesiyle ayakta durma."""
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    return [
        _make_observation(
            track_id, "standing", center_x, foot_y, height, timestamp=i * dt, frame_index=i
        )
        for i in range(n_frames)
    ]


def walking_sequence(
    track_id: int = 1,
    duration_s: float = 3.0,
    fps: float = 15.0,
    start_x: float = 100.0,
    speed_px_s: float = 60.0,
    foot_y: float = 300.0,
    height: float = 200.0,
) -> list[PersonObservation]:
    """Govde dik kalarak sabit hizda yatay yurume (FALL negatif)."""
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    return [
        _make_observation(
            track_id,
            "standing",
            start_x + speed_px_s * i * dt,
            foot_y,
            height,
            timestamp=i * dt,
            frame_index=i,
        )
        for i in range(n_frames)
    ]


def crouching_sequence(
    track_id: int = 1,
    duration_s: float = 3.0,
    fps: float = 15.0,
    center_x: float = 320.0,
    foot_y: float = 300.0,
    height: float = 200.0,
) -> list[PersonObservation]:
    """Govde dik kalarak cokme/oturma (FALL negatif ornegi, CLAUDE.md)."""
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    return [
        _make_observation(
            track_id, "crouching", center_x, foot_y, height, timestamp=i * dt, frame_index=i
        )
        for i in range(n_frames)
    ]


def climbing_sequence(
    track_id: int = 1,
    duration_s: float = 2.0,
    fps: float = 15.0,
    center_x: float = 320.0,
    start_foot_y: float = 300.0,
    rise_px_s: float = 80.0,
    height: float = 200.0,
) -> list[PersonObservation]:
    """Bilekler bas seviyesinin ustunde VE ayak noktasi zamanla yukseliyor
    (tirmanma, CLAUDE.md Bolum 12.1 sira 2). `rise_px_s=0` ile ayni fonksiyon,
    bilekler yukarida ama yukselme olmayan (topu almak icin uzanma) CLIMB
    negatif senaryosunu da uretir."""
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    observations: list[PersonObservation] = []
    for i in range(n_frames):
        t = i * dt
        foot_y = start_foot_y - rise_px_s * t
        kp_dict = _pose_keypoints("standing", center_x, foot_y, height)
        nose_y = kp_dict["nose"][1]
        # Bilekleri bas seviyesinin ustune tasi (cite tutunma/tirmanma durusu).
        lw = kp_dict["left_wrist"]
        rw = kp_dict["right_wrist"]
        kp_dict["left_wrist"] = (lw[0], nose_y - 0.05 * height, 0.85)
        kp_dict["right_wrist"] = (rw[0], nose_y - 0.05 * height, 0.85)

        keypoints = tuple(Keypoint(*kp_dict[name]) for name in COCO_KEYPOINT_NAMES)
        bbox = _bbox_from_keypoints(kp_dict, pad=height * 0.05)
        observations.append(
            PersonObservation(
                track_id=track_id,
                bbox=bbox,
                keypoints=keypoints,
                score=0.9,
                timestamp=t,
                frame_index=i,
                frame_width=DEFAULT_FRAME_WIDTH,
                frame_height=DEFAULT_FRAME_HEIGHT,
            )
        )
    return observations


def fall_then_immobile_sequence(
    track_id: int = 1,
    fps: float = 15.0,
    pre_fall_s: float = 1.0,
    fall_duration_s: float = 0.4,
    immobile_s: float = 12.0,
    center_x: float = 320.0,
    foot_y: float = 300.0,
    height: float = 200.0,
) -> list[PersonObservation]:
    """Ayakta durma -> hizli dusme -> yerde hareketsiz kalma (FALL + IMMOBILE pozitif)."""
    dt = 1.0 / fps
    observations: list[PersonObservation] = []
    frame_index = 0
    t = 0.0

    pre_frames = int(pre_fall_s * fps)
    for _ in range(pre_frames):
        observations.append(
            _make_observation(track_id, "standing", center_x, foot_y, height, t, frame_index)
        )
        t += dt
        frame_index += 1

    # Dusme: govde dikten yataya, kisa surede (hip_drop_speed esigini
    # asmasi icin birkaç kare icinde buyuk dusey hareket).
    fall_frames = max(2, int(fall_duration_s * fps))
    for step in range(1, fall_frames + 1):
        ratio = step / fall_frames
        # Ara karelerde "cokuk" (crouching) durus, son karede tam "lying"
        # pozuna gecis -> kisa surede buyuk dusey hareket (hip_drop_speed).
        pose: Pose = "lying" if ratio >= 1.0 else "crouching"
        kp_dict = _pose_keypoints(pose, center_x, foot_y, height)
        keypoints = tuple(Keypoint(*kp_dict[name]) for name in COCO_KEYPOINT_NAMES)
        bbox = _bbox_from_keypoints(kp_dict, pad=height * 0.05)
        observations.append(
            PersonObservation(
                track_id=track_id,
                bbox=bbox,
                keypoints=keypoints,
                score=0.9,
                timestamp=t,
                frame_index=frame_index,
                frame_width=DEFAULT_FRAME_WIDTH,
                frame_height=DEFAULT_FRAME_HEIGHT,
            )
        )
        t += dt
        frame_index += 1

    immobile_frames = int(immobile_s * fps)
    for _ in range(immobile_frames):
        # Pozisyon tamamen sabit: gercek hareketsizligi temsil eder.
        kp_dict = _pose_keypoints("lying", center_x, foot_y, height)
        keypoints = tuple(Keypoint(*kp_dict[name]) for name in COCO_KEYPOINT_NAMES)
        bbox = _bbox_from_keypoints(kp_dict, pad=height * 0.05)
        observations.append(
            PersonObservation(
                track_id=track_id,
                bbox=bbox,
                keypoints=keypoints,
                score=0.9,
                timestamp=t,
                frame_index=frame_index,
                frame_width=DEFAULT_FRAME_WIDTH,
                frame_height=DEFAULT_FRAME_HEIGHT,
            )
        )
        t += dt
        frame_index += 1

    return observations


def fight_sequence(
    track_ids: tuple[int, int] = (1, 2),
    duration_s: float = 2.0,
    fps: float = 15.0,
    center_x: float = 320.0,
    foot_y: float = 300.0,
    height: float = 200.0,
    separation: float = 0.15,
    wrist_amplitude: float = 0.35,
) -> dict[int, list[PersonObservation]]:
    """Yakin mesafede iki kisi, hizli sallanan bilekler (FIGHT pozitif).

    `separation`, kisiler arasi mesafeyi bbox yuksekligine gore normalize
    tanimlar. `wrist_amplitude` bilek salinim genligini (bbox yuksekligine
    gore) belirler; yuksek frekansli salinim, normalize bilek hizini
    `fight.wrist_speed` esiginin uzerine cikarmak icin kullanilir.
    """
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    track_a, track_b = track_ids
    offset = separation * height

    sequences: dict[int, list[PersonObservation]] = {track_a: [], track_b: []}
    for i in range(n_frames):
        t = i * dt
        wrist_swing = wrist_amplitude * height * (1 if i % 2 == 0 else -1)

        for track_id, cx in ((track_a, center_x - offset / 2), (track_b, center_x + offset / 2)):
            kp_dict = _pose_keypoints("standing", cx, foot_y, height)
            # Bilekleri hizla saga/sola sallayarak yuksek normalize hiz uret.
            lw = kp_dict["left_wrist"]
            rw = kp_dict["right_wrist"]
            kp_dict["left_wrist"] = (lw[0] + wrist_swing, lw[1], lw[2])
            kp_dict["right_wrist"] = (rw[0] + wrist_swing, rw[1], rw[2])

            keypoints = tuple(Keypoint(*kp_dict[name]) for name in COCO_KEYPOINT_NAMES)
            bbox = _bbox_from_keypoints(kp_dict, pad=height * 0.05)
            sequences[track_id].append(
                PersonObservation(
                    track_id=track_id,
                    bbox=bbox,
                    keypoints=keypoints,
                    score=0.9,
                    timestamp=t,
                    frame_index=i,
                    frame_width=DEFAULT_FRAME_WIDTH,
                    frame_height=DEFAULT_FRAME_HEIGHT,
                )
            )
    return sequences


def calm_pair_sequence(
    track_ids: tuple[int, int] = (1, 2),
    duration_s: float = 2.0,
    fps: float = 15.0,
    center_x: float = 320.0,
    foot_y: float = 300.0,
    height: float = 200.0,
    separation: float = 0.15,
) -> dict[int, list[PersonObservation]]:
    """Yakin mesafede, sakin duran iki kisi (FIGHT negatif: yakinlik var ama
    bilek hizi yok -> oyun/sakalasma veya sohbet ile karismamali)."""
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    track_a, track_b = track_ids
    offset = separation * height

    sequences: dict[int, list[PersonObservation]] = {track_a: [], track_b: []}
    for i in range(n_frames):
        t = i * dt
        for track_id, cx in ((track_a, center_x - offset / 2), (track_b, center_x + offset / 2)):
            sequences[track_id].append(
                _make_observation(track_id, "standing", cx, foot_y, height, t, i)
            )
    return sequences


def crowd_sequence(
    n_people: int = 10,
    fps: float = 15.0,
    scattered_s: float = 2.0,
    gather_s: float = 2.0,
    center_x: float = 320.0,
    foot_y: float = 300.0,
    height: float = 150.0,
    scattered_spread: float = 3.0,
    gathered_radius: float = 0.3,
) -> dict[int, list[PersonObservation]]:
    """Once dagilmis duran, sonra kisa surede bir noktada toplanan kisiler
    (CROWD pozitif: ani yogunluk artisi)."""
    dt = 1.0 / fps
    scattered_frames = int(scattered_s * fps)
    gather_frames = int(gather_s * fps)

    sequences: dict[int, list[PersonObservation]] = {i: [] for i in range(1, n_people + 1)}
    for person in range(n_people):
        track_id = person + 1
        angle = 2 * math.pi * person / n_people
        scattered_x = center_x + math.cos(angle) * scattered_spread * height
        scattered_y = foot_y + math.sin(angle) * scattered_spread * height * 0.3
        gathered_x = center_x + math.cos(angle) * gathered_radius * height
        gathered_y = foot_y + math.sin(angle) * gathered_radius * height

        frame_index = 0
        for i in range(scattered_frames):
            t = i * dt
            sequences[track_id].append(
                _make_observation(
                    track_id, "standing", scattered_x, scattered_y, height, t, frame_index
                )
            )
            frame_index += 1

        for i in range(gather_frames):
            ratio = (i + 1) / gather_frames
            x = scattered_x + (gathered_x - scattered_x) * ratio
            y = scattered_y + (gathered_y - scattered_y) * ratio
            t = (scattered_frames + i) * dt
            sequences[track_id].append(
                _make_observation(track_id, "standing", x, y, height, t, frame_index)
            )
            frame_index += 1

    return sequences


def scattered_sequence(
    n_people: int = 10,
    fps: float = 15.0,
    duration_s: float = 4.0,
    center_x: float = 320.0,
    foot_y: float = 300.0,
    height: float = 150.0,
    spread: float = 3.0,
) -> dict[int, list[PersonObservation]]:
    """Kisiler sureklli dagilmis durur, hicbir zaman kalabalik olusmaz (CROWD negatif)."""
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    sequences: dict[int, list[PersonObservation]] = {i: [] for i in range(1, n_people + 1)}
    for person in range(n_people):
        track_id = person + 1
        angle = 2 * math.pi * person / n_people
        x = center_x + math.cos(angle) * spread * height
        y = foot_y + math.sin(angle) * spread * height * 0.3
        for i in range(n_frames):
            sequences[track_id].append(
                _make_observation(track_id, "standing", x, y, height, i * dt, i)
            )
    return sequences


def panic_sequence(
    n_people: int = 8,
    fps: float = 15.0,
    calm_s: float = 1.0,
    panic_s: float = 1.0,
    center_x: float = 320.0,
    center_y: float = 240.0,
    calm_radius: float = 50.0,
    panic_speed_px_s: float = 300.0,
    height: float = 150.0,
) -> dict[int, list[PersonObservation]]:
    """Once sakin dururken aniden ortak bir merkezden disa dogru kosusma
    (PANIC pozitif, CLAUDE.md Bolum 12.1 sira 3)."""
    dt = 1.0 / fps
    calm_frames = int(calm_s * fps)
    panic_frames = int(panic_s * fps)

    sequences: dict[int, list[PersonObservation]] = {}
    for person in range(n_people):
        track_id = person + 1
        angle = 2 * math.pi * person / n_people
        start_x = center_x + math.cos(angle) * calm_radius
        start_y = center_y + math.sin(angle) * calm_radius * 0.5
        dir_x, dir_y = math.cos(angle), math.sin(angle) * 0.5
        norm = math.hypot(dir_x, dir_y) or 1.0
        dir_x, dir_y = dir_x / norm, dir_y / norm

        observations: list[PersonObservation] = []
        frame_index = 0
        for i in range(calm_frames):
            t = i * dt
            observations.append(
                _make_observation(track_id, "standing", start_x, start_y, height, t, frame_index)
            )
            frame_index += 1

        for i in range(panic_frames):
            elapsed = i * dt
            t = calm_frames * dt + elapsed
            x = start_x + dir_x * panic_speed_px_s * elapsed
            y = start_y + dir_y * panic_speed_px_s * elapsed
            observations.append(
                _make_observation(track_id, "standing", x, y, height, t, frame_index)
            )
            frame_index += 1

        sequences[track_id] = observations
    return sequences


def herd_walking_sequence(
    n_people: int = 8,
    fps: float = 15.0,
    duration_s: float = 2.0,
    start_x: float = 100.0,
    start_y: float = 240.0,
    spacing: float = 40.0,
    speed_px_s: float = 60.0,
    height: float = 150.0,
) -> dict[int, list[PersonObservation]]:
    """Herkes bastan sona ayni yonde, sabit hizda yuruyor (PANIC negatif:
    ani hiz artisi yok)."""
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    sequences: dict[int, list[PersonObservation]] = {}
    for person in range(n_people):
        track_id = person + 1
        y = start_y + (person - n_people / 2) * spacing
        observations = []
        for i in range(n_frames):
            t = i * dt
            x = start_x + speed_px_s * t
            observations.append(_make_observation(track_id, "standing", x, y, height, t, i))
        sequences[track_id] = observations
    return sequences


def convergent_rush_sequence(
    n_people: int = 8,
    fps: float = 15.0,
    calm_s: float = 1.0,
    rush_s: float = 1.0,
    center_x: float = 320.0,
    center_y: float = 240.0,
    calm_radius: float = 150.0,
    rush_speed_px_s: float = 50.0,
    height: float = 150.0,
) -> dict[int, list[PersonObservation]]:
    """Once sakin dururken aniden TEK bir merkeze (ornek: ayni cikis
    kapisina) dogru kosma (PANIC negatif: hiz artisi var ama disa dogru
    acilma yok, tersine merkeze yakinlasma var). `rush_speed_px_s`,
    kisilerin merkezi gecip karsi tarafa savrulmasini (bu durumda son
    konum merkeze gore yanlislikla "disa dogru" gibi olculur) onlemek
    icin `calm_radius`'u asmayacak kadar dusuk tutulur."""
    dt = 1.0 / fps
    calm_frames = int(calm_s * fps)
    rush_frames = int(rush_s * fps)

    sequences: dict[int, list[PersonObservation]] = {}
    for person in range(n_people):
        track_id = person + 1
        angle = 2 * math.pi * person / n_people
        start_x = center_x + math.cos(angle) * calm_radius
        start_y = center_y + math.sin(angle) * calm_radius * 0.5
        dir_x, dir_y = -math.cos(angle), -math.sin(angle) * 0.5
        norm = math.hypot(dir_x, dir_y) or 1.0
        dir_x, dir_y = dir_x / norm, dir_y / norm

        observations: list[PersonObservation] = []
        frame_index = 0
        for i in range(calm_frames):
            t = i * dt
            observations.append(
                _make_observation(track_id, "standing", start_x, start_y, height, t, frame_index)
            )
            frame_index += 1

        for i in range(rush_frames):
            elapsed = i * dt
            t = calm_frames * dt + elapsed
            x = start_x + dir_x * rush_speed_px_s * elapsed
            y = start_y + dir_y * rush_speed_px_s * elapsed
            observations.append(
                _make_observation(track_id, "standing", x, y, height, t, frame_index)
            )
            frame_index += 1

        sequences[track_id] = observations
    return sequences


_SCENARIOS = {
    "standing": lambda: {1: standing_sequence()},
    "walking": lambda: {1: walking_sequence()},
    "crouching": lambda: {1: crouching_sequence()},
    "fall-immobile": lambda: {1: fall_then_immobile_sequence()},
    "climbing": lambda: {1: climbing_sequence()},
    "fence-reach": lambda: {1: climbing_sequence(rise_px_s=0.0)},
    "fight": fight_sequence,
    "calm-pair": calm_pair_sequence,
    "crowd": crowd_sequence,
    "scattered": scattered_sequence,
    "panic": panic_sequence,
    "herd-walking": herd_walking_sequence,
    "convergent-rush": convergent_rush_sequence,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dedektor testleri icin sentetik keypoint dizisi uretir (ozet yazdirir)."
    )
    parser.add_argument("scenario", choices=sorted(_SCENARIOS))
    args = parser.parse_args(argv)

    sequences = _SCENARIOS[args.scenario]()
    for track_id, obs_list in sequences.items():
        duration = obs_list[-1].timestamp - obs_list[0].timestamp if obs_list else 0.0
        print(f"track {track_id}: {len(obs_list)} gozlem, {duration:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
