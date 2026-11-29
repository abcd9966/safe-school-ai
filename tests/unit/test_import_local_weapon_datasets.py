from __future__ import annotations

from scripts.import_local_weapon_datasets import (
    _is_known_duplicate,
    _remap_label_text,
    _remap_line,
    _voc_xml_to_yolo_lines,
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


def _make_voc(objects: list[dict]) -> str:
    objects_xml = "".join(_OBJECT_TEMPLATE.format(**obj) for obj in objects)
    return _VOC_TEMPLATE.format(objects=objects_xml)


def test_known_duplicate_detects_armas_case_insensitive() -> None:
    assert _is_known_duplicate("armas (123).jpg")
    assert _is_known_duplicate("2_train_Armas_55_jpg.rf.abc123.jpg")
    assert not _is_known_duplicate("ABbframe00154.jpg")
    assert not _is_known_duplicate("random_photo.jpg")


def test_remap_line_maps_known_class() -> None:
    assert _remap_line("0 0.5 0.5 0.2 0.2", {0: 2}) == "2 0.5 0.5 0.2 0.2"


def test_remap_line_drops_unknown_class() -> None:
    assert _remap_line("5 0.5 0.5 0.2 0.2", {0: 2}) is None


def test_remap_line_returns_none_for_blank() -> None:
    assert _remap_line("", {0: 2}) is None


def test_remap_label_text_reorders_and_skips_blank_lines() -> None:
    raw = "0 0.1 0.1 0.1 0.1\n\n1 0.2 0.2 0.1 0.1\n"
    result = _remap_label_text(raw, {0: 0, 1: 2})
    assert result == "0 0.1 0.1 0.1 0.1\n2 0.2 0.2 0.1 0.1\n"


def test_remap_label_text_reversed_class_order() -> None:
    """archive(4)'un siniflari (knife=0, pistol=1) archive(1)'den (pistol=0,
    knife=1) ters sirada; iki farkli class_map ayni fonksiyonla dogru calismali."""
    raw = "0 0.1 0.1 0.1 0.1\n1 0.2 0.2 0.1 0.1\n"
    # archive(4): knife=0->2, pistol=1->0
    result = _remap_label_text(raw, {0: 2, 1: 0})
    assert result == "2 0.1 0.1 0.1 0.1\n0 0.2 0.2 0.1 0.1\n"


def test_remap_label_text_all_unknown_yields_empty() -> None:
    raw = "7 0.1 0.1 0.1 0.1\n8 0.2 0.2 0.1 0.1\n"
    assert _remap_label_text(raw, {0: 0}) == ""


def test_voc_xml_handgun_maps_to_class_0() -> None:
    xml = _make_voc([{"name": "Handgun", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50}])
    lines = _voc_xml_to_yolo_lines(xml, {"handgun": 0, "short_rifle": 1, "knife": 2})
    assert lines == ["0 0.150000 0.300000 0.200000 0.400000"]


def test_voc_xml_short_rifle_maps_to_class_1_case_insensitive() -> None:
    xml = _make_voc([{"name": "Short_Rifle", "xmin": 0, "ymin": 0, "xmax": 20, "ymax": 20}])
    lines = _voc_xml_to_yolo_lines(xml, {"handgun": 0, "short_rifle": 1, "knife": 2})
    assert lines[0].startswith("1 ")


def test_voc_xml_unknown_class_name_is_dropped() -> None:
    xml = _make_voc([{"name": "Rifle", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50}])
    lines = _voc_xml_to_yolo_lines(xml, {"handgun": 0, "short_rifle": 1, "knife": 2})
    assert lines == []


def test_voc_xml_no_objects_yields_empty_list() -> None:
    xml = _make_voc([])
    assert _voc_xml_to_yolo_lines(xml, {"handgun": 0}) == []


def test_voc_xml_mixed_classes_keeps_only_known() -> None:
    xml = _make_voc(
        [
            {"name": "Handgun", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50},
            {"name": "Rifle", "xmin": 60, "ymin": 60, "xmax": 80, "ymax": 80},
            {"name": "Knife", "xmin": 0, "ymin": 0, "xmax": 20, "ymax": 20},
        ]
    )
    lines = _voc_xml_to_yolo_lines(xml, {"handgun": 0, "knife": 2})
    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("2 ")
