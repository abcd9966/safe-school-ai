from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from safeschool.config import SafeSchoolConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]

VALID_CONFIG: dict = {
    "sources": [{"id": "bahce_1", "uri": 0, "max_fps": 15}],
    "model": {
        "pose_weights": "yolo11n-pose.pt",
        "conf": 0.4,
        "device": "auto",
        "keypoint_conf_threshold": 0.3,
    },
    "zones": [
        {
            "name": "cati_merdiveni",
            "camera_id": "bahce_1",
            "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5], [0.1, 0.5]],
            "active_hours": "always",
        }
    ],
    "schedule": {"school_hours": {"weekdays": "08:00-17:00"}},
    "detectors": {
        "fall": {
            "torso_angle_deg": 60,
            "aspect_ratio": 1.0,
            "hip_drop_speed": 1.2,
            "immobile_seconds": 10,
        },
        "fight": {"proximity": 0.8, "wrist_speed": 2.5, "min_duration_s": 1.5, "window_s": 3.0},
        "crowd": {"min_people": 8, "radius": 1.5, "rise_window_s": 10},
        "intrusion": {"min_dwell_s": 2.0},
        "climb": {"min_duration_s": 1.0, "min_rise_ratio": 0.5},
        "panic": {
            "reference_window_s": 1.0,
            "speed_increase_ratio": 3.0,
            "min_people": 4,
            "divergence_ratio": 0.6,
        },
        "unattended": {
            "stationary_minutes": 5.0,
            "match_distance_ratio": 0.05,
            "no_person_radius": 0.15,
            "max_missed_s": 2.0,
        },
    },
    "alerts": {"confirm_k": 3, "confirm_n": 5, "cooldown_s": 30, "timeout_min": 15},
    "privacy": {"blur_strength": 35, "save_clips": False},
    "retention": {"days": None},
}


def test_valid_config_loads() -> None:
    config = SafeSchoolConfig.model_validate(VALID_CONFIG)
    assert config.sources[0].id == "bahce_1"
    assert config.zones[0].camera_id == "bahce_1"
    assert config.retention.days is None


def test_missing_required_field_raises() -> None:
    bad = deepcopy(VALID_CONFIG)
    del bad["model"]
    with pytest.raises(ValidationError):
        SafeSchoolConfig.model_validate(bad)


def test_zone_with_unknown_camera_raises() -> None:
    bad = deepcopy(VALID_CONFIG)
    bad["zones"][0]["camera_id"] = "bilinmeyen_kamera"
    with pytest.raises(ValueError, match="tanimsiz"):
        SafeSchoolConfig.model_validate(bad)


def test_confirm_k_greater_than_n_raises() -> None:
    bad = deepcopy(VALID_CONFIG)
    bad["alerts"]["confirm_k"] = 10
    bad["alerts"]["confirm_n"] = 2
    with pytest.raises(ValueError, match="confirm_k"):
        SafeSchoolConfig.model_validate(bad)


def test_retention_days_can_be_a_positive_integer() -> None:
    ok = deepcopy(VALID_CONFIG)
    ok["retention"]["days"] = 7
    config = SafeSchoolConfig.model_validate(ok)
    assert config.retention.days == 7


def test_load_config_from_default_yaml() -> None:
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert len(config.sources) >= 1
    assert config.retention.days is None


def test_load_config_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(REPO_ROOT / "configs" / "does_not_exist.yaml")


def test_weapon_detector_defaults_to_disabled() -> None:
    config = SafeSchoolConfig.model_validate(VALID_CONFIG)
    assert config.detectors.weapon.model_weights is None
    assert config.detectors.weapon.enabled_cameras == []


def test_weapon_enabled_cameras_with_unknown_camera_raises() -> None:
    bad = deepcopy(VALID_CONFIG)
    bad["detectors"]["weapon"] = {"enabled_cameras": ["bilinmeyen_kamera"]}
    with pytest.raises(ValueError, match="tanimsiz"):
        SafeSchoolConfig.model_validate(bad)


def test_weapon_enabled_cameras_with_known_camera_is_valid() -> None:
    ok = deepcopy(VALID_CONFIG)
    ok["detectors"]["weapon"] = {
        "model_weights": "weapon.pt",
        "enabled_cameras": ["bahce_1"],
    }
    config = SafeSchoolConfig.model_validate(ok)
    assert config.detectors.weapon.enabled_cameras == ["bahce_1"]
    assert config.detectors.weapon.model_weights == "weapon.pt"


def test_fight_pose_verifier_defaults_to_disabled() -> None:
    config = SafeSchoolConfig.model_validate(VALID_CONFIG)
    assert config.detectors.fight.verifier_weights is None
    assert config.detectors.fight.verifier_threshold == 0.5
