from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from safeschool.analysis.pose_fight_classifier import (
    DEFAULT_SEQ_LEN,
    FEATURE_DIM,
    PoseFightNet,
    TorchPoseFightVerifier,
    extract_pair_features,
    flip_pair_features,
    save_fight_pose_checkpoint,
    swap_pair_features,
)
from safeschool.vision.pose_detector import (
    BoundingBox,
    Keypoint,
    PersonObservation,
)
from scripts.extract_fight_poses import extract_windows_from_tracks
from scripts.make_synthetic import calm_pair_sequence, fight_sequence
from scripts.train_fight_pose import _build_synthetic_dataset, train_model


def _scale_observation(obs: PersonObservation, factor: float) -> PersonObservation:
    bbox = BoundingBox(
        x1=obs.bbox.x1 * factor,
        y1=obs.bbox.y1 * factor,
        x2=obs.bbox.x2 * factor,
        y2=obs.bbox.y2 * factor,
    )
    kps = tuple(Keypoint(kp.x * factor, kp.y * factor, kp.confidence) for kp in obs.keypoints)
    return PersonObservation(
        track_id=obs.track_id,
        bbox=bbox,
        keypoints=kps,
        score=obs.score,
        timestamp=obs.timestamp,
        frame_index=obs.frame_index,
        frame_width=int(obs.frame_width * factor),
        frame_height=int(obs.frame_height * factor),
    )


def _shift_observation(obs: PersonObservation, dx: float, dy: float) -> PersonObservation:
    bbox = BoundingBox(
        x1=obs.bbox.x1 + dx,
        y1=obs.bbox.y1 + dy,
        x2=obs.bbox.x2 + dx,
        y2=obs.bbox.y2 + dy,
    )
    kps = tuple(Keypoint(kp.x + dx, kp.y + dy, kp.confidence) for kp in obs.keypoints)
    return PersonObservation(
        track_id=obs.track_id,
        bbox=bbox,
        keypoints=kps,
        score=obs.score,
        timestamp=obs.timestamp,
        frame_index=obs.frame_index,
        frame_width=obs.frame_width,
        frame_height=obs.frame_height,
    )


def test_extract_pair_features_shape_and_empty_handling() -> None:
    empty = extract_pair_features([], [], seq_len=DEFAULT_SEQ_LEN)
    assert empty.shape == (DEFAULT_SEQ_LEN, FEATURE_DIM)
    assert empty.dtype == np.float32
    assert np.all(empty == 0.0)

    seq = fight_sequence(duration_s=2.0, fps=15.0)
    feats = extract_pair_features(seq[1], seq[2], seq_len=DEFAULT_SEQ_LEN)
    assert feats.shape == (DEFAULT_SEQ_LEN, FEATURE_DIM)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))


def test_extract_pair_features_is_scale_and_translation_invariant() -> None:
    seq = fight_sequence(duration_s=2.0, fps=15.0)
    base = extract_pair_features(seq[1], seq[2], seq_len=DEFAULT_SEQ_LEN)

    scaled_a = [_scale_observation(o, 2.5) for o in seq[1]]
    scaled_b = [_scale_observation(o, 2.5) for o in seq[2]]
    feats_scaled = extract_pair_features(scaled_a, scaled_b, seq_len=DEFAULT_SEQ_LEN)
    assert np.allclose(base, feats_scaled, atol=1e-4)

    shifted_a = [_shift_observation(o, 300.0, -120.0) for o in seq[1]]
    shifted_b = [_shift_observation(o, 300.0, -120.0) for o in seq[2]]
    feats_shifted = extract_pair_features(shifted_a, shifted_b, seq_len=DEFAULT_SEQ_LEN)
    assert np.allclose(base, feats_shifted, atol=1e-4)


def test_flip_and_swap_augmentations_are_involutions() -> None:
    seq = fight_sequence(duration_s=1.5, fps=15.0)
    feats = extract_pair_features(seq[1], seq[2], seq_len=DEFAULT_SEQ_LEN)

    flipped_once = flip_pair_features(feats)
    assert not np.allclose(feats, flipped_once)
    assert np.allclose(feats, flip_pair_features(flipped_once))

    swapped_once = swap_pair_features(feats)
    assert not np.allclose(feats, swapped_once)
    assert np.allclose(feats, swap_pair_features(swapped_once))


def test_checkpoint_roundtrip_loads_with_weights_only(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = PoseFightNet(feature_dim=FEATURE_DIM, hidden_dim=32)
    ckpt_path = tmp_path / "pose_fight.pt"
    save_fight_pose_checkpoint(
        ckpt_path, model, seq_len=DEFAULT_SEQ_LEN, min_confidence=0.3, threshold=0.55
    )

    verifier = TorchPoseFightVerifier(ckpt_path, device="cpu")
    seq = fight_sequence(duration_s=2.0, fps=15.0)
    prob = verifier.predict_fight_probability(seq[1], seq[2])
    assert 0.0 <= prob <= 1.0
    assert verifier.default_threshold == 0.55


def test_extract_windows_from_tracks_finds_close_pair_and_ignores_single() -> None:
    seq = fight_sequence(duration_s=2.0, fps=15.0)
    assert extract_windows_from_tracks({1: seq[1]}, seq_len=DEFAULT_SEQ_LEN) == []

    windows = extract_windows_from_tracks(seq, seq_len=DEFAULT_SEQ_LEN, stride=6)
    assert len(windows) >= 2
    assert all(w.shape == (DEFAULT_SEQ_LEN, FEATURE_DIM) for w in windows)


def test_train_model_on_synthetic_sequences_separates_fight_from_calm(tmp_path: Path) -> None:
    x_tr, y_tr, x_va, y_va = _build_synthetic_dataset(seq_len=DEFAULT_SEQ_LEN, n_per_class=24)
    out_ckpt = tmp_path / "best_pose_fight.pt"
    metrics = train_model(
        x_tr,
        y_tr,
        x_va,
        y_va,
        output_path=out_ckpt,
        epochs=15,
        batch_size=16,
        hidden_dim=32,
        device="cpu",
        seed=42,
    )
    assert out_ckpt.exists()
    assert metrics["f1"] >= 0.9

    verifier = TorchPoseFightVerifier(out_ckpt, device="cpu")
    fight = fight_sequence(duration_s=2.0, fps=15.0)
    calm = calm_pair_sequence(duration_s=2.0, fps=15.0)
    p_fight = verifier.predict_fight_probability(fight[1], fight[2])
    p_calm = verifier.predict_fight_probability(calm[1], calm[2])
    assert p_fight > 0.7
    assert p_calm < 0.3
