from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.train_weapon import CLASS_NAMES, build_dataset, train


def _write_image(path: Path, size: int = 32) -> None:
    array = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    Image.fromarray(array).save(path)


def _make_labeled_source(root: Path, with_label_for_second: bool = True) -> Path:
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)

    _write_image(images / "a.jpg")
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")  # handgun

    _write_image(images / "b.jpg")
    if with_label_for_second:
        (labels / "b.txt").write_text("2 0.5 0.5 0.3 0.3\n", encoding="utf-8")  # knife
    # etiketsizse b.txt yazilmaz -> arka plan ornegi olarak eklenir

    return root


def _make_hard_negative_dir(root: Path) -> Path:
    images = root / "images"
    images.mkdir(parents=True)
    _write_image(images / "phone.jpg")
    return root


def test_build_dataset_merges_source_and_hard_negatives(tmp_path: Path) -> None:
    source = _make_labeled_source(tmp_path / "source1")
    hard_neg = _make_hard_negative_dir(tmp_path / "hardneg")
    output_dir = tmp_path / "merged"

    data_yaml_path = build_dataset([source], [hard_neg], output_dir)

    images = list((output_dir / "images").glob("*.jpg"))
    labels = list((output_dir / "labels").glob("*.txt"))
    assert len(images) == 3  # a.jpg, b.jpg, phone.jpg
    assert len(labels) == 3

    hard_neg_label = output_dir / "labels" / "hardneg0_phone.txt"
    assert hard_neg_label.exists()
    assert hard_neg_label.read_text(encoding="utf-8") == ""

    assert data_yaml_path.exists()
    assert data_yaml_path.name == "data.yaml"


def test_build_dataset_missing_label_becomes_background(tmp_path: Path) -> None:
    source = _make_labeled_source(tmp_path / "source1", with_label_for_second=False)
    output_dir = tmp_path / "merged"

    build_dataset([source], [], output_dir)

    unlabeled = output_dir / "labels" / "src0_b.txt"
    assert unlabeled.exists()
    assert unlabeled.read_text(encoding="utf-8") == ""


def test_build_dataset_raises_for_missing_images_folder(tmp_path: Path) -> None:
    empty_source = tmp_path / "nope"
    empty_source.mkdir()
    with pytest.raises(FileNotFoundError):
        build_dataset([empty_source], [], tmp_path / "out")


def test_build_dataset_raises_when_no_images_at_all(tmp_path: Path) -> None:
    source = tmp_path / "source1"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir(parents=True)
    with pytest.raises(ValueError, match="hic goruntu"):
        build_dataset([source], [], tmp_path / "out")


def test_train_weapon_end_to_end_with_tiny_synthetic_dataset(tmp_path: Path) -> None:
    """CLAUDE_CODE_PROMPT kabul kriteri: egitim scripti kucuk bir ornek
    setle uctan uca calisiyor. Sentetik (gercek silah icermeyen) kucuk
    goruntulerle, gercek bir YOLO ince-ayar dongusu (1 epoch) calistirir."""
    source = _make_labeled_source(tmp_path / "source1")
    output_dir = tmp_path / "dataset"
    data_yaml_path = build_dataset([source], [], output_dir)

    save_dir = train(
        data_yaml_path, base_weights="yolo11n.pt", epochs=1, imgsz=32, device="cpu"
    )

    assert Path(save_dir).exists()
    assert (Path(save_dir) / "weights" / "last.pt").exists()
    assert list(CLASS_NAMES) == ["handgun", "long_gun", "knife"]
