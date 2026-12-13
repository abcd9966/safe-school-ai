"""`aggregate_at_threshold` saf toplama mantiginin birim testleri.

Zor negatif degerlendirmesinde tum goruntuler negatiftir; dolayisiyla esigi
gecen her tespit bir yanlis pozitiftir. Esik yukseldikce FP azalmalidir."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_weapon_hard_negatives.py"
_spec = importlib.util.spec_from_file_location("evaluate_weapon_hard_negatives", _SCRIPT)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
# dataclass tanimlarinin cozulebilmesi icin modul sys.modules'a kaydedilmeli
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)

ImageResult = _module.ImageResult
aggregate_at_threshold = _module.aggregate_at_threshold


def test_clean_set_has_no_false_positives() -> None:
    """Hicbir tespit uretmeyen zor negatifler: her esikte FP = 0."""
    results = [
        ImageResult(category="phone", n_persons=1, n_crops=2, detections=[]),
        ImageResult(category="umbrella", n_persons=1, n_crops=1, detections=[]),
    ]
    summary = aggregate_at_threshold(results, 0.5)
    assert summary.fp_images == 0
    assert summary.fp_crops == 0
    assert summary.per_class == {}


def test_counts_false_positives_above_threshold() -> None:
    results = [
        ImageResult(
            category="toy_gun",
            n_persons=1,
            n_crops=2,
            detections=[("handgun", 0.9), ("handgun", 0.3)],
        ),
        ImageResult(category="phone", n_persons=1, n_crops=1, detections=[("knife", 0.6)]),
    ]
    summary = aggregate_at_threshold(results, 0.5)
    # Iki goruntu de esigi gecen en az bir tespit iceriyor
    assert summary.fp_images == 2
    # 0.3'luk tespit elenir -> 2 kirpinti (0.9 handgun + 0.6 knife)
    assert summary.fp_crops == 2
    assert summary.per_class == {"handgun": 1, "knife": 1}
    assert summary.per_category_fp_images == {"toy_gun": 1, "phone": 1}


def test_higher_threshold_reduces_false_positives() -> None:
    results = [
        ImageResult(category="phone", n_persons=1, n_crops=1, detections=[("handgun", 0.55)]),
    ]
    assert aggregate_at_threshold(results, 0.5).fp_images == 1
    assert aggregate_at_threshold(results, 0.7).fp_images == 0


def test_threshold_is_inclusive() -> None:
    """conf == esik degeri FP sayilir (>= karsilastirmasi)."""
    results = [
        ImageResult(category="stick", n_persons=1, n_crops=1, detections=[("long_gun", 0.5)]),
    ]
    assert aggregate_at_threshold(results, 0.5).fp_images == 1
