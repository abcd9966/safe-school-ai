from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from safeschool.config import load_config
from scripts.evaluate_smoke_fire_hard_negatives import (
    count_events,
    evaluate_category,
    format_report,
)


def test_brief_flicker_does_not_open_event_but_sustained_does() -> None:
    config = load_config("configs/default.yaml")
    hi = config.detectors.smoke_fire.conf + 0.1
    flicker = [(i * 0.2, hi if i in (3, 4, 5) else 0.0) for i in range(30)]  # ~0.6 sn
    sustained = [(i * 0.2, hi) for i in range(30)]  # 6 sn
    assert count_events(flicker, config) == 0
    assert count_events(sustained, config) == 1


def test_evaluate_category_counts_images_and_video(tmp_path: Path) -> None:
    category = tmp_path / "buhar"
    category.mkdir()
    cv2.imwrite(str(category / "a.png"), np.zeros((8, 8, 3), dtype=np.uint8))
    writer = cv2.VideoWriter(
        str(category / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (16, 16)
    )
    for _ in range(40):  # 4 sn > SMOKE_FIRE min_duration_s
        writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.release()

    config = load_config("configs/default.yaml")
    result = evaluate_category(category, lambda image: 0.9, config, sample_fps=5.0)

    assert result.images == 1
    assert result.videos == 1
    assert result.frame_fp_rate(0.5) == 1.0
    assert result.video_events == 1
    assert "buhar" in format_report([result], [0.5])
