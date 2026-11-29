from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.train_weapon import CLASS_NAMES, _split_assignment, build_dataset, train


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


def _make_labeled_source_with_n_images(root: Path, n: int) -> Path:
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for i in range(n):
        _write_image(images / f"img{i}.jpg")
        (labels / f"img{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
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


def test_split_assignment_proportions_are_approximately_correct() -> None:
    assignment = _split_assignment(count=100, val_ratio=0.2, test_ratio=0.1, seed=42)
    assert len(assignment) == 100
    assert assignment.count("val") == 20
    assert assignment.count("test") == 10
    assert assignment.count("train") == 70


def test_split_assignment_is_deterministic_for_same_seed() -> None:
    first = _split_assignment(count=50, val_ratio=0.2, test_ratio=0.2, seed=7)
    second = _split_assignment(count=50, val_ratio=0.2, test_ratio=0.2, seed=7)
    assert first == second


def test_split_assignment_differs_across_seeds() -> None:
    first = _split_assignment(count=50, val_ratio=0.2, test_ratio=0.2, seed=1)
    second = _split_assignment(count=50, val_ratio=0.2, test_ratio=0.2, seed=2)
    assert first != second


def test_split_assignment_with_zero_val_and_test_is_all_train() -> None:
    assignment = _split_assignment(count=20, val_ratio=0.0, test_ratio=0.0, seed=42)
    assert assignment == ["train"] * 20


def test_build_dataset_default_has_no_split_train_equals_val(tmp_path: Path) -> None:
    """Varsayilan davranis (val_ratio=test_ratio=0) hicbir alt klasor
    olusturmaz -- eski (mekanizma dogrulama) davranisiyla tam uyumlu."""
    source = _make_labeled_source_with_n_images(tmp_path / "source1", n=10)
    output_dir = tmp_path / "merged"

    data_yaml_path = build_dataset([source], [], output_dir)

    assert not (output_dir / "images" / "train").exists()
    assert len(list((output_dir / "images").glob("*.jpg"))) == 10
    content = data_yaml_path.read_text(encoding="utf-8")
    assert "train: images\n" in content
    assert "val: images\n" in content


def test_build_dataset_with_val_ratio_creates_train_val_subdirs(tmp_path: Path) -> None:
    source = _make_labeled_source_with_n_images(tmp_path / "source1", n=20)
    output_dir = tmp_path / "merged"

    data_yaml_path = build_dataset([source], [], output_dir, val_ratio=0.25)

    train_images = list((output_dir / "images" / "train").glob("*.jpg"))
    val_images = list((output_dir / "images" / "val").glob("*.jpg"))
    assert len(train_images) == 15
    assert len(val_images) == 5
    assert not (output_dir / "images" / "test").exists()

    for image_path in train_images + val_images:
        label_path = output_dir / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
        assert label_path.exists()

    content = data_yaml_path.read_text(encoding="utf-8")
    assert "train: images/train" in content
    assert "val: images/val" in content
    assert "test:" not in content


def test_build_dataset_with_val_and_test_ratio_creates_three_subdirs(tmp_path: Path) -> None:
    source = _make_labeled_source_with_n_images(tmp_path / "source1", n=20)
    output_dir = tmp_path / "merged"

    build_dataset([source], [], output_dir, val_ratio=0.2, test_ratio=0.2)

    assert len(list((output_dir / "images" / "train").glob("*.jpg"))) == 12
    assert len(list((output_dir / "images" / "val").glob("*.jpg"))) == 4
    assert len(list((output_dir / "images" / "test").glob("*.jpg"))) == 4


def test_build_dataset_raises_if_split_ratios_leave_no_train_data(tmp_path: Path) -> None:
    source = _make_labeled_source_with_n_images(tmp_path / "source1", n=10)
    with pytest.raises(ValueError, match="val_ratio"):
        build_dataset([source], [], tmp_path / "out", val_ratio=0.6, test_ratio=0.4)


def test_split_is_deterministic_across_build_dataset_runs(tmp_path: Path) -> None:
    source1 = _make_labeled_source_with_n_images(tmp_path / "source1", n=20)
    build_dataset([source1], [], tmp_path / "run1", val_ratio=0.25, seed=123)

    source2 = _make_labeled_source_with_n_images(tmp_path / "source2", n=20)
    build_dataset([source2], [], tmp_path / "run2", val_ratio=0.25, seed=123)

    names1 = sorted(p.name for p in (tmp_path / "run1" / "images" / "val").glob("*.jpg"))
    names2 = sorted(p.name for p in (tmp_path / "run2" / "images" / "val").glob("*.jpg"))
    assert names1 == names2
