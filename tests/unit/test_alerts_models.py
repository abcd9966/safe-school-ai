from __future__ import annotations

from safeschool.alerts.models import EventCandidate, EventType, Severity


def test_severity_values_match_claude_md_vocabulary() -> None:
    assert Severity.INFO.value == "BILGI"
    assert Severity.WARNING.value == "UYARI"
    assert Severity.CRITICAL.value == "KRITIK"


def test_event_candidate_defaults() -> None:
    candidate = EventCandidate(
        event_type=EventType.FALL,
        severity=Severity.WARNING,
        score=0.9,
        camera_id="bahce_1",
        track_ids=(7,),
        timestamp=123.0,
    )
    assert candidate.zone_name is None
    assert candidate.details == {}


def test_event_candidate_details_are_independent_per_instance() -> None:
    first = EventCandidate(
        event_type=EventType.CROWD,
        severity=Severity.INFO,
        score=0.5,
        camera_id="bahce_1",
        track_ids=(),
        timestamp=0.0,
    )
    first.details["people"] = 5
    second = EventCandidate(
        event_type=EventType.CROWD,
        severity=Severity.INFO,
        score=0.5,
        camera_id="bahce_1",
        track_ids=(),
        timestamp=0.0,
    )
    assert second.details == {}
