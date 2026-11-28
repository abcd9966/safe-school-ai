from __future__ import annotations

from pathlib import Path

from scripts.fetch_weapon_datasets import (
    _remap_sohas_label_file,
    _remap_sohas_label_line,
    _voc_to_yolo_lines,
)

_VOC_TEMPLATE = """<?xml version="1.0" ?>
<annotation>
  <size>
    <width>200</width>
    <height>100</height>
    <depth>3</depth>
  </size>
  {objects}
</annotation>
"""

_OBJECT_TEMPLATE = """
  <object>
    <name>{name}</name>
    <bndbox>
      <xmin>{xmin}</xmin>
      <ymin>{ymin}</ymin>
      <xmax>{xmax}</xmax>
      <ymax>{ymax}</ymax>
    </bndbox>
  </object>
"""


def _write_voc(tmp_path: Path, objects: list[dict]) -> Path:
    objects_xml = "".join(_OBJECT_TEMPLATE.format(**obj) for obj in objects)
    path = tmp_path / "sample.xml"
    path.write_text(_VOC_TEMPLATE.format(objects=objects_xml), encoding="utf-8")
    return path


def test_voc_pistol_maps_to_handgun_class_0(tmp_path: Path) -> None:
    path = _write_voc(
        tmp_path, [{"name": "pistol", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50}]
    )
    lines = _voc_to_yolo_lines(path)
    assert lines == ["0 0.150000 0.300000 0.200000 0.400000"]


def test_voc_knife_maps_to_knife_class_2(tmp_path: Path) -> None:
    path = _write_voc(tmp_path, [{"name": "knife", "xmin": 0, "ymin": 0, "xmax": 20, "ymax": 20}])
    lines = _voc_to_yolo_lines(path)
    assert lines[0].startswith("2 ")


def test_voc_unknown_class_is_dropped(tmp_path: Path) -> None:
    path = _write_voc(
        tmp_path, [{"name": "smartphone", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50}]
    )
    lines = _voc_to_yolo_lines(path)
    assert lines == []


def test_voc_mixed_objects_keeps_only_known_classes(tmp_path: Path) -> None:
    path = _write_voc(
        tmp_path,
        [
            {"name": "pistol", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50},
            {"name": "smartphone", "xmin": 60, "ymin": 60, "xmax": 80, "ymax": 80},
            {"name": "knife", "xmin": 0, "ymin": 0, "xmax": 20, "ymax": 20},
        ],
    )
    lines = _voc_to_yolo_lines(path)
    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("2 ")


def test_sohas_pistol_class_maps_to_handgun() -> None:
    assert _remap_sohas_label_line("0 0.5 0.5 0.2 0.2") == "0 0.5 0.5 0.2 0.2"


def test_sohas_knife_class_maps_to_our_knife_id() -> None:
    assert _remap_sohas_label_line("2 0.5 0.5 0.2 0.2") == "2 0.5 0.5 0.2 0.2"


def test_sohas_confuser_classes_are_dropped() -> None:
    # 1=smartphone, 3=monedero, 4=billete, 5=tarjeta (CLAUDE.md zor negatifler)
    for confuser_class in (1, 3, 4, 5):
        assert _remap_sohas_label_line(f"{confuser_class} 0.5 0.5 0.2 0.2") is None


def test_remap_sohas_label_file_keeps_weapons_drops_confusers_and_skips_blank_lines() -> None:
    raw = "0 0.1 0.1 0.1 0.1\n1 0.2 0.2 0.1 0.1\n\n2 0.3 0.3 0.1 0.1\n"
    result = _remap_sohas_label_file(raw)
    assert result == "0 0.1 0.1 0.1 0.1\n2 0.3 0.3 0.1 0.1\n"


def test_remap_sohas_label_file_all_confusers_yields_empty_background_label() -> None:
    raw = "1 0.2 0.2 0.1 0.1\n3 0.3 0.3 0.1 0.1\n"
    assert _remap_sohas_label_file(raw) == ""
