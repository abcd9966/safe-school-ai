"""Her track icin son N saniyelik gozlem gecmisi; kaybolan track temizligi.

CLAUDE.md Bolum 4: dedektorler yalnizca bu gecmis uzerinde calisir, kareye
erismez. Track ID'ler gecicidir; bu arabellek disinda kalici saklanmaz.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from safeschool.analysis.smoothing import KeypointSmoother
from safeschool.vision.pose_detector import PersonObservation


@dataclass
class TrackHistory:
    """Bir track'in son `window_seconds` saniyelik gozlem dizisi (eskiden yeniye)."""

    track_id: int
    observations: deque[PersonObservation] = field(default_factory=deque)

    @property
    def last(self) -> PersonObservation:
        return self.observations[-1]


class TrackBuffer:
    """Aktif track'lerin kayan pencereli gecmisini tutar.

    Bir track'in en son gozlemi `window_seconds`'tan daha eski kaldiginda
    (yani bir sureligine kareden kaybolduğunda) tamamen silinir.
    """

    def __init__(
        self,
        window_seconds: float,
        smooth_keypoints: bool = True,
        min_cutoff: float = 1.0,
        beta: float = 1.5,
        d_cutoff: float = 1.0,
        min_confidence: float = 0.3,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds sifirdan buyuk olmalidir")
        self._window_seconds = window_seconds
        self._smooth_keypoints = smooth_keypoints
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._min_confidence = min_confidence
        self._tracks: dict[int, TrackHistory] = {}
        self._smoothers: dict[int, KeypointSmoother] = {}

    def update(self, observations: Sequence[PersonObservation], now: float) -> None:
        """Yeni karedeki gozlemleri ekler ve kaybolan/eskimis track'leri temizler."""
        for obs in observations:
            if obs.track_id is None:
                continue
            if self._smooth_keypoints:
                smoother = self._smoothers.get(obs.track_id)
                if smoother is None:
                    smoother = KeypointSmoother(
                        min_cutoff=self._min_cutoff,
                        beta=self._beta,
                        d_cutoff=self._d_cutoff,
                        min_confidence=self._min_confidence,
                    )
                    self._smoothers[obs.track_id] = smoother
                obs = smoother.smooth(obs)

            history = self._tracks.get(obs.track_id)
            if history is None:
                history = TrackHistory(track_id=obs.track_id)
                self._tracks[obs.track_id] = history
            history.observations.append(obs)
            self._trim(history, now)

        stale_ids = [
            track_id
            for track_id, history in self._tracks.items()
            if not history.observations or (now - history.last.timestamp) > self._window_seconds
        ]
        for track_id in stale_ids:
            del self._tracks[track_id]
            self._smoothers.pop(track_id, None)

    def _trim(self, history: TrackHistory, now: float) -> None:
        while history.observations:
            age = now - history.observations[0].timestamp
            if age <= self._window_seconds:
                break
            history.observations.popleft()

    def get(self, track_id: int) -> TrackHistory | None:
        return self._tracks.get(track_id)

    def active_tracks(self) -> Mapping[int, TrackHistory]:
        return self._tracks

    def __len__(self) -> int:
        return len(self._tracks)
