from __future__ import annotations

from scripts.import_fasdd_cv import _remap_fasdd_label_text, _remap_fasdd_line


def test_fasdd_fire_class_0_maps_to_our_fire_class_1() -> None:
    assert _remap_fasdd_line("0 0.5 0.5 0.2 0.2") == "1 0.5 0.5 0.2 0.2"


def test_fasdd_smoke_class_1_maps_to_our_smoke_class_0() -> None:
    assert _remap_fasdd_line("1 0.5 0.5 0.2 0.2") == "0 0.5 0.5 0.2 0.2"


def test_remap_fasdd_line_returns_none_for_blank() -> None:
    assert _remap_fasdd_line("") is None


def test_remap_fasdd_label_text_swaps_classes_and_skips_blank_lines() -> None:
    raw = "0 0.1 0.1 0.1 0.1\n\n1 0.2 0.2 0.1 0.1\n"
    result = _remap_fasdd_label_text(raw)
    assert result == "1 0.1 0.1 0.1 0.1\n0 0.2 0.2 0.1 0.1\n"


def test_remap_fasdd_label_text_empty_input_yields_empty_background() -> None:
    assert _remap_fasdd_label_text("") == ""


def test_remap_fasdd_label_text_multiple_objects_same_image() -> None:
    raw = "1 0.35 0.42 0.13 0.49\n0 0.34 0.66 0.03 0.1\n"
    result = _remap_fasdd_label_text(raw)
    assert result == "0 0.35 0.42 0.13 0.49\n1 0.34 0.66 0.03 0.1\n"
