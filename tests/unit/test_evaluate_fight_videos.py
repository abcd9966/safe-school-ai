from __future__ import annotations

from collections.abc import Sequence

from safeschool.alerts.manager import AlertManager
from safeschool.analysis.detectors.fight import FightDetector
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import PersonObservation
from scripts.evaluate_fight_videos import (
    RULE_ONLY,
    VideoResult,
    score_candidates,
    setting_names,
    summarize,
)
from scripts.make_synthetic import calm_pair_sequence, fight_sequence

THRESHOLDS = [0.5, 0.7]
WINDOW_S = 3.0


class _FixedVerifier:
    def __init__(self, prob: float) -> None:
        self.prob = prob
        self.calls = 0

    def predict_fight_probability(
        self, obs_a: Sequence[PersonObservation], obs_b: Sequence[PersonObservation]
    ) -> float:
        self.calls += 1
        return self.prob


def _replay(sequences: dict[int, list[PersonObservation]], verifier: _FixedVerifier, label: int):
    detector = FightDetector(
        proximity=0.8, wrist_speed=2.5, min_duration_s=1.5, window_s=WINDOW_S,
        keypoint_conf_threshold=0.3,
    )
    names = setting_names(THRESHOLDS, with_verifier=True)
    managers = {n: AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30, timeout_min=15)
                for n in names}
    result = VideoResult(path="synthetic", label=label, first_alarm_s={n: None for n in names})
    n_frames = len(next(iter(sequences.values())))
    for i in range(n_frames):
        tracks = {}
        for tid, obs in sequences.items():
            history = TrackHistory(track_id=tid)
            history.observations.extend(obs[: i + 1])
            tracks[tid] = history
        now = sequences[1][i].timestamp
        rule = detector.evaluate(tracks, camera_id="eval", now=now)
        per = score_candidates(rule, tracks, verifier, THRESHOLDS, now - WINDOW_S, result)
        for n in names:
            if managers[n].process(per.get(n, []), now=now) and result.first_alarm_s[n] is None:
                result.first_alarm_s[n] = now
    return result, names


def test_verifier_threshold_gates_rule_alarm() -> None:
    verifier = _FixedVerifier(prob=0.6)
    result, _ = _replay(fight_sequence(duration_s=3.0, fps=15.0), verifier, label=1)

    assert verifier.calls > 0
    assert result.first_alarm_s[RULE_ONLY] is not None
    assert result.first_alarm_s["kural+dog@0.5"] is not None  # 0.6 >= 0.5 gecer
    assert result.first_alarm_s["kural+dog@0.7"] is None  # 0.6 < 0.7 elenir
    assert result.max_verifier_prob == 0.6


def test_calm_pair_produces_no_alarm_and_no_verifier_call() -> None:
    verifier = _FixedVerifier(prob=0.99)
    result, _ = _replay(calm_pair_sequence(duration_s=3.0, fps=15.0), verifier, label=0)

    assert verifier.calls == 0  # dogrulayici yalnizca kural adayinda cagrilir
    assert all(v is None for v in result.first_alarm_s.values())


def test_summarize_counts_recall_and_false_alarm() -> None:
    names = [RULE_ONLY]
    results = [
        VideoResult("a", 1, first_alarm_s={RULE_ONLY: 1.0}),
        VideoResult("b", 1, first_alarm_s={RULE_ONLY: None}),
        VideoResult("c", 0, first_alarm_s={RULE_ONLY: 2.0}),
        VideoResult("d", 0, first_alarm_s={RULE_ONLY: None}),
    ]
    text = "\n".join(summarize(results, names))
    assert "TP 1/2, FP 1/2" in text
    assert "50.0%" in text


def test_rule_grid_names_are_distinct() -> None:
    from scripts.evaluate_fight_videos import parse_rule, rule_prefix

    rule = parse_rule("1.5,1,0.5")
    assert rule == (1.5, 1.0, 0.5)
    assert rule_prefix(rule) == "kural[1.5/1/0.5]"
    assert rule_prefix(None) == RULE_ONLY
    assert setting_names([0.5], True, rule_prefix(rule)) == [
        "kural[1.5/1/0.5]", "kural[1.5/1/0.5]+dog@0.5"
    ]
