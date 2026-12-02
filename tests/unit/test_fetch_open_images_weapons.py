from __future__ import annotations

import csv
from pathlib import Path

from scripts.fetch_open_images_weapons import _boxes_to_yolo_lines, _collect_boxes

_CSV_FIELDS = [
    "ImageID",
    "Source",
    "LabelName",
    "Confidence",
    "XMin",
    "XMax",
    "YMin",
    "YMax",
    "IsOccluded",
    "IsTruncated",
    "IsGroupOf",
    "IsDepiction",
    "IsInside",
]


def _write_bbox_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            full_row = dict.fromkeys(_CSV_FIELDS, "0")
            full_row.update(row)
            writer.writerow(full_row)


def test_boxes_to_yolo_lines_converts_xyxy_to_cxcywh() -> None:
    lines = _boxes_to_yolo_lines([(0, 0.2, 0.4, 0.3, 0.5)])
    assert lines == ["0 0.300000 0.400000 0.200000 0.200000"]


def test_boxes_to_yolo_lines_handles_multiple_boxes() -> None:
    lines = _boxes_to_yolo_lines([(0, 0.0, 0.2, 0.0, 0.2), (1, 0.5, 0.9, 0.5, 0.9)])
    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("1 ")


def test_collect_boxes_maps_known_labels_and_groups_by_image(tmp_path: Path) -> None:
    csv_path = tmp_path / "bbox.csv"
    _write_bbox_csv(
        csv_path,
        [
            {
                "ImageID": "img1",
                "LabelName": "/m/0gxl3",  # Handgun -> 0
                "XMin": "0.1",
                "XMax": "0.3",
                "YMin": "0.1",
                "YMax": "0.3",
            },
            {
                "ImageID": "img1",
                "LabelName": "/m/06c54",  # Rifle -> 1
                "XMin": "0.4",
                "XMax": "0.6",
                "YMin": "0.4",
                "YMax": "0.6",
            },
            {
                "ImageID": "img2",
                "LabelName": "/m/06nrc",  # Shotgun -> 1
                "XMin": "0.0",
                "XMax": "0.5",
                "YMin": "0.0",
                "YMax": "0.5",
            },
        ],
    )

    boxes_by_image = _collect_boxes(csv_path)

    assert set(boxes_by_image.keys()) == {"img1", "img2"}
    assert len(boxes_by_image["img1"]) == 2
    assert boxes_by_image["img1"][0][0] == 0
    assert boxes_by_image["img1"][1][0] == 1
    assert boxes_by_image["img2"][0][0] == 1


def test_collect_boxes_drops_unrelated_labels(tmp_path: Path) -> None:
    csv_path = tmp_path / "bbox.csv"
    _write_bbox_csv(
        csv_path,
        [
            {
                "ImageID": "img1",
                "LabelName": "/m/0k4j",  # Car - not a weapon class
                "XMin": "0.1",
                "XMax": "0.3",
                "YMin": "0.1",
                "YMax": "0.3",
            },
        ],
    )

    boxes_by_image = _collect_boxes(csv_path)

    assert boxes_by_image == {}
