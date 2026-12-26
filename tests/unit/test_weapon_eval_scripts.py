from __future__ import annotations

from pathlib import Path

import pytest

from scripts.evaluate_weapon_negative_videos import apply_overrides
from scripts.evaluate_weapon_positive_videos import GtEvent, gt_events, segment_fps
from scripts.mine_video_hard_negatives import list_videos
from scripts.split_handcrop_dataset import video_group_key


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        # Ayni CCTV bolumunun iki farkli veri setindeki kopyalari ayni gruba duser
        (
            "src7_mockattack_Cam5-From09-47-49To09-48-30_x264_frame_12_left_0123456789",
            "cam:Cam5-From09-47-49To09-48-30_x264",
        ),
        (
            "src2_cctvgun_4_train_Cam5-From09-47-49To09-48-30_x264_frame_95_jpg.rf."
            "d9f6a559ad044cdb1b3ab659d2c8f2a1_right_abcdef0123",
            "cam:Cam5-From09-47-49To09-48-30_x264",
        ),
        # Kucultulmus kopya, asil kare ile ayni grupta
        (
            "Cam1-From09-23-00To10-03-25_Segment_0_x264_frame_7_ds320_left_0123456789",
            "cam:Cam1-From09-23-00To10-03-25_Segment_0_x264",
        ),
        # Video madencisi: kare numarasi atilir, video kalir
        ("rwfneg_train_NonFight_0002_f55_left_86a3511891", "rwfneg:train_NonFight_0002"),
        # Ardisik video kareleri tek koleksiyon
        ("src1_train_KravMagaTraining344_right_40199ff944", "set:kravmagatraining"),
        ("src4_gkyolo_KravMagaTraining20890_jpg.rf.e9f0d1_left_0123456789", "set:kravmagatraining"),
        ("src11_ytgdd_pTyPn3eo1ng_30_60_000040_left_0123456789", "set:ptypn3eo1ng"),
    ],
)
def test_video_group_key(stem: str, expected: str) -> None:
    assert video_group_key(stem) == expected


def test_gt_events_merges_short_gaps() -> None:
    flags = [False, True, True, False, True, False, False, False, False, True]
    # 2 fps: kare 3'teki 0,5 sn bosluk birlesir, 4 -> 9 arasi 2,5 sn ayri olay
    assert gt_events(flags, fps=2.0, merge_gap_s=1.0) == [
        GtEvent(0.5, 2.5),
        GtEvent(4.5, 5.0),
    ]


def test_segment_fps_uses_time_range_only_for_whole_segments() -> None:
    assert segment_fps("Cam5-From09-30-04To09-30-42-Guns_x264", 140, 3.5) == pytest.approx(
        140 / 38
    )
    assert segment_fps("Cam1-From09-23-00To10-03-25_Segment_0_x264", 115, 3.5) == 3.5


def test_apply_overrides_sets_nested_yaml_values() -> None:
    raw: dict = {"alerts": {"confirm_k": 3}}
    apply_overrides(raw, ["alerts.per_type.WEAPON={confirm_k: 4, confirm_n: 6}"])
    assert raw["alerts"]["per_type"]["WEAPON"] == {"confirm_k": 4, "confirm_n": 6}
    assert raw["alerts"]["confirm_k"] == 3


def test_list_videos_holds_out_every_kth(tmp_path: Path) -> None:
    for i in range(10):
        (tmp_path / f"v{i}.avi").write_bytes(b"")
    keep, dev = list_videos(tmp_path, 5)
    assert [v.name for v in dev] == ["v0.avi", "v5.avi"]
    assert len(keep) == 8 and not set(keep) & set(dev)
