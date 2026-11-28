from __future__ import annotations

from scripts.import_local_weapon_datasets import (
    _is_known_duplicate,
    _remap_label_text,
    _remap_line,
)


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
