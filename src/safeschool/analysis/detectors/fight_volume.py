"""Grup merkezli iskelet hacmi ile kavga dedektoru (takipten bagimsiz).

Her `eval_interval_s`de bir, son karedeki etkilesim gruplari icin
`analysis.fight_volume` hacmi cizilir ve siniflandirici olasilik verir.
Bolgeler degerlendirmeler arasinda konum ortusmesiyle (IoU) eslenir; track
kimligi kullanilmaz, cunku kavgada kimlikler parcalanir.

Zamansal dogrulama: bir grup, son `confirm_n` degerlendirmenin en az
`confirm_k` tanesinde esigi gectiyse "aktif"tir ve aktif oldugu surece HER
tick'te aday uretir (AlertManager'in kare bazli k-of-n'i boylece tek
degerlendirmelik gurultuyu degil, surekli kavgayi gorur). Alarm anahtari
kamera basina tektir (`track_ids=()`): kimlik degisimi yeni olay acmaz.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.fight_volume import (
    Region,
    VolumeSpec,
    candidate_regions,
    frames_from_tracks,
    render_volume,
    sample_window,
)
from safeschool.analysis.track_buffer import TrackHistory


class VolumeClassifierProtocol(Protocol):
    spec: VolumeSpec

    def predict(self, volumes: list[np.ndarray]) -> list[float]: ...


@dataclass
class _GroupState:
    region: Region
    hits: deque[bool] = field(default_factory=deque)
    last_prob: float = 0.0
    active_since: float | None = None
    last_seen: float = 0.0


class VolumeFightDetector(BaseDetector):
    def __init__(
        self,
        classifier: VolumeClassifierProtocol,
        threshold: float,
        eval_interval_s: float,
        confirm_k: int,
        confirm_n: int,
        critical_duration_s: float,
        match_iou: float = 0.2,
    ) -> None:
        if not 0 < confirm_k <= confirm_n:
            raise ValueError("0 < confirm_k <= confirm_n olmali")
        self._clf = classifier
        self._spec = classifier.spec
        self._threshold = threshold
        self._interval = eval_interval_s
        self._k = confirm_k
        self._n = confirm_n
        self._critical_s = critical_duration_s
        self._match_iou = match_iou
        self._groups: list[_GroupState] = []
        self._last_eval: float | None = None

    def _match(self, region: Region) -> _GroupState | None:
        best, best_iou = None, self._match_iou
        for g in self._groups:
            iou = g.region.iou(region)
            if iou >= best_iou:
                best, best_iou = g, iou
        return best

    def _run_evaluation(self, tracks: Mapping[int, TrackHistory], now: float) -> None:
        frames = frames_from_tracks(tracks)
        seen: set[int] = set()
        window = sample_window(frames, now, self._spec)
        if window is not None:
            regions = candidate_regions(window, self._spec)
            if regions:
                volumes = [render_volume(window, r, self._spec) for r, _ in regions]
                probs = self._clf.predict(volumes)
                for (region, _), prob in zip(regions, probs, strict=True):
                    state = self._match(region)
                    if state is None:
                        state = _GroupState(region=region)
                        self._groups.append(state)
                    state.region = region
                    state.last_prob = prob
                    state.last_seen = now
                    state.hits.append(prob >= self._threshold)
                    seen.add(id(state))
        for g in self._groups:
            if id(g) not in seen:
                g.hits.append(False)
            while len(g.hits) > self._n:
                g.hits.popleft()
            if sum(g.hits) >= self._k:
                if g.active_since is None:
                    g.active_since = now
            else:
                g.active_since = None
        # n degerlendirme boyunca hic gorulmeyen gruplari birak
        keep_s = self._interval * self._n
        self._groups = [g for g in self._groups if any(g.hits) or now - g.last_seen < keep_s]

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        if self._last_eval is None or now - self._last_eval >= self._interval - 1e-6:
            self._last_eval = now
            self._run_evaluation(tracks, now)

        active = [g for g in self._groups if g.active_since is not None]
        if not active:
            return []
        best = max(active, key=lambda g: g.last_prob)
        duration = now - min(g.active_since for g in active if g.active_since is not None)
        severity = Severity.CRITICAL if duration >= self._critical_s else Severity.WARNING
        cx, cy = best.region.center
        return [
            EventCandidate(
                event_type=EventType.FIGHT,
                severity=severity,
                score=best.last_prob,
                camera_id=camera_id,
                track_ids=(),
                timestamp=now,
                details={
                    "volume_prob": round(best.last_prob, 4),
                    "active_groups": len(active),
                    "duration_s": round(duration, 2),
                    "region_cx": round(cx, 1),
                    "region_cy": round(cy, 1),
                    "region_side": round(best.region.side, 1),
                },
            )
        ]
