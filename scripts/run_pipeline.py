"""Video kaynagini okuyan test/calistirma scripti.

Iki mod var:
- Varsayilan (debug): poz tespiti + takip overlay'i (bbox, iskelet, track ID,
  FPS); gercek depolama/alarm olmadan hizli gorsel dogrulama icin (Faz 1-2).
- `--db` verildiginde: `safeschool.pipeline.Pipeline` ile tam uctan uca
  calisir (poz/takip -> dedektorler -> alarm yoneticisi -> SQLite kaydi,
  Faz 3-5). Olaylar veritabanina ve `--snapshot-dir`e (ham, anonimlestirilmemis
  -- CLAUDE.md Bolum 3 madde 2 ile Faz 5 kararina gore) yazilir.
- `--db` + `--all-sources`: config'teki TUM kaynaklar tek surecte, kamera
  basina ayri thread'de calisir (`safeschool.supervisor`). Coken kamera
  digerlerini durdurmadan yeniden baslatilir.
"""

from __future__ import annotations

import argparse
import logging
import time

import cv2
import numpy as np

from safeschool.config import SourceConfig, load_config
from safeschool.config_watcher import OverridesWatcher
from safeschool.ingest.video_source import VideoSource
from safeschool.logging_setup import setup_logging
from safeschool.pipeline import Pipeline
from safeschool.supervisor import MultiCameraSupervisor, PipelineFactory
from safeschool.vision.inference import ModelRegistry
from safeschool.vision.pose_detector import SKELETON_EDGES, PersonObservation
from safeschool.vision.tracker import PoseTracker

logger = logging.getLogger(__name__)

_KEYPOINT_CONF_THRESHOLD = 0.3


def _parse_source(value: str) -> str | int:
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAFE SCHOOL AI video + poz/takip test scripti")
    parser.add_argument(
        "--source",
        type=_parse_source,
        help="Webcam index, video dosyasi yolu veya rtsp:// URI",
    )
    parser.add_argument("--max-fps", type=float, default=15.0)
    parser.add_argument("--show", action="store_true", help="Ekranda goster (sadece debug modu)")
    parser.add_argument(
        "--no-pose", action="store_true", help="Poz tespiti/takibi calistirma, sadece video oku"
    )
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--log-level", default="INFO")

    parser.add_argument(
        "--db",
        default=None,
        help=(
            "Verilirse tam pipeline (dedektorler + alarm + kayit) calisir; "
            "olaylar bu SQLite dosyasina yazilir."
        ),
    )
    parser.add_argument("--config", default="configs/default.yaml", help="--db modu icin config")
    parser.add_argument(
        "--overrides",
        default="configs/overrides.yaml",
        help="Dashboard'in yazdigi overrides dosyasi (varsa taban config'e birlestirilir)",
    )
    parser.add_argument(
        "--stream-port",
        type=int,
        default=None,
        help="Verilirse isaretli kareleri bu portta MJPEG olarak yayinlar (dashboard Canli)",
    )
    parser.add_argument(
        "--snapshot-dir", default="data/events", help="--db modu icin olay goruntuleri klasoru"
    )
    parser.add_argument(
        "--all-sources",
        action="store_true",
        help="--db modu: config'teki tum kameralari tek surecte paralel calistir",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help=(
            "--db modu icin config'teki hangi kamera/esik/bolge ayari "
            "kullanilsin (varsayilan: ilk kaynak)"
        ),
    )
    return parser


def _draw_overlay(
    image: np.ndarray, observations: list[PersonObservation], fps: float
) -> np.ndarray:
    for obs in observations:
        x1, y1, x2, y2 = (int(v) for v in (obs.bbox.x1, obs.bbox.y1, obs.bbox.x2, obs.bbox.y2))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID {obs.track_id}" if obs.track_id is not None else "ID ?"
        cv2.putText(
            image, label, (x1, max(y1 - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

        points = obs.keypoints
        for i, j in SKELETON_EDGES:
            if points[i].confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            if points[j].confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            p1 = (int(points[i].x), int(points[i].y))
            p2 = (int(points[j].x), int(points[j].y))
            cv2.line(image, p1, p2, (255, 128, 0), 2)
        for kp in points:
            if kp.confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            cv2.circle(image, (int(kp.x), int(kp.y)), 3, (0, 0, 255), -1)

    cv2.putText(image, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    return image


def _run_debug_overlay(args: argparse.Namespace) -> int:
    if args.source is None:
        raise SystemExit("--source gereklidir (debug modu, --db verilmedi)")

    source = VideoSource(args.source, max_fps=args.max_fps)
    source.start()

    tracker: PoseTracker | None = None
    if not args.no_pose:
        tracker = PoseTracker(weights=args.pose_weights, conf=args.conf, device=args.device)

    window_name = "SAFE SCHOOL AI - Faz 1-2"
    frame_count = 0
    measured_fps = 0.0
    started_at = time.monotonic()

    try:
        while True:
            frame = source.read(timeout=0.3)
            if frame is None:
                if source.ended:
                    logger.info("Video kaynagi sona erdi.")
                    break
                # Canli kaynak (webcam/RTSP) yeniden baglaniyor olabilir;
                # VideoSource bunu kendi icinde yonetir, script beklemeye devam eder.
                continue

            frame_count += 1
            elapsed = time.monotonic() - started_at
            measured_fps = frame_count / elapsed if elapsed > 0 else 0.0

            observations: list[PersonObservation] = []
            if tracker is not None:
                observations = tracker.track(frame.image, frame.timestamp, frame.index)

            if args.show:
                display = _draw_overlay(frame.image.copy(), observations, measured_fps)
                cv2.imshow(window_name, display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif frame_count % 30 == 0:
                logger.info(
                    "Kare %d, FPS: %.1f, kisi: %d", frame_count, measured_fps, len(observations)
                )
    except KeyboardInterrupt:
        logger.info("Kullanici tarafindan durduruldu.")
    finally:
        source.stop()
        if args.show:
            cv2.destroyAllWindows()

    logger.info("Toplam %d kare okundu, ortalama FPS: %.1f", frame_count, measured_fps)
    return 0


_SEVERITY_BGR = {"BILGI": (255, 162, 90), "UYARI": (36, 165, 245), "KRITIK": (82, 90, 255)}


def _build_stream_observer(port: int):  # noqa: ANN202 - closure tipi acik degil
    """Tek kamera: MJPEG sunucusunu baslatir ve per-kare observer dondurur."""
    from safeschool.api.mjpeg_stream import FrameBroadcaster, start_mjpeg_server

    broadcaster = FrameBroadcaster()
    start_mjpeg_server(broadcaster, port=port)
    return _make_stream_observer(broadcaster)


_STREAM_SKELETON_BGR = (255, 198, 62)
_STREAM_JOINT_BGR = (245, 245, 245)
# Yeni olaya karisan kisilerin cercevesi panelde bu kadar sure vurgulanir.
_STREAM_HIGHLIGHT_S = 4.0


def _draw_stream_overlay(
    image: np.ndarray, observations: list[PersonObservation], hot: dict[int, tuple[int, int, int]]
) -> None:
    """Panel yayini icin sade cizim: iskelet ve olaya karisan kisinin cercevesi.

    Kimlik numarasi, FPS ve metin cizilmez; olay metni panelde gosterilir.
    """
    for obs in observations:
        points = obs.keypoints
        color = hot.get(obs.track_id) if obs.track_id is not None else None
        line_color = color or _STREAM_SKELETON_BGR
        for i, j in SKELETON_EDGES:
            if points[i].confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            if points[j].confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            p1 = (int(points[i].x), int(points[i].y))
            p2 = (int(points[j].x), int(points[j].y))
            cv2.line(image, p1, p2, line_color, 2, cv2.LINE_AA)
        for kp in points:
            if kp.confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            cv2.circle(image, (int(kp.x), int(kp.y)), 3, _STREAM_JOINT_BGR, -1, cv2.LINE_AA)
        if color is not None:
            x1, y1, x2, y2 = (int(v) for v in (obs.bbox.x1, obs.bbox.y1, obs.bbox.x2, obs.bbox.y2))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)


def _make_stream_observer(broadcaster):  # noqa: ANN001, ANN202 - closure tipi acik degil
    """Kareyi KOPYALAYIP isaretler (ham frame.image degismez); iskelet cizer ve
    yeni olaya karisan kisileri birkac saniye olay rengiyle vurgular."""
    highlights: dict[int, tuple[tuple[int, int, int], float]] = {}

    def observer(frame, observations, new_events) -> None:  # noqa: ANN001
        now = time.monotonic()
        for event in new_events:
            color = _SEVERITY_BGR.get(event.severity.value, (0, 0, 255))
            for track_id in event.track_ids:
                highlights[track_id] = (color, now + _STREAM_HIGHLIGHT_S)
        for track_id in [t for t, (_c, until) in highlights.items() if until < now]:
            del highlights[track_id]
        canvas = frame.image.copy()
        _draw_stream_overlay(canvas, observations, {t: c for t, (c, _u) in highlights.items()})
        ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            broadcaster.update(buffer.tobytes())

    return observer


def _run_all_sources(args: argparse.Namespace) -> int:
    if args.source is not None or args.camera is not None:
        raise SystemExit("--all-sources ile --source/--camera birlikte kullanilamaz")
    config = load_config(args.config, overrides_path=args.overrides)
    # --stream-port: tek sunucu, kamera basina /stream/<kamera_id> (panel coklu gorunum).
    hub = None
    if args.stream_port:
        from safeschool.api.mjpeg_stream import BroadcasterHub, start_mjpeg_server

        hub = BroadcasterHub()
        for source in config.sources:
            hub.get(source.id)
        start_mjpeg_server(hub, port=args.stream_port)
    # Tum kameralar ayni model orneklerini paylasir; poz ve COCO modelleri
    # kameralar arasi toplu (batch) cikarimla calisir.
    registry = ModelRegistry(
        max_batch=config.inference.resolve_max_batch(len(config.sources)),
        max_wait_ms=config.inference.max_wait_ms,
    )

    def factory_for(source: SourceConfig) -> PipelineFactory:
        def build() -> Pipeline:
            return Pipeline.from_config(
                config=config,
                source=source,
                db_path=args.db,
                snapshot_dir=args.snapshot_dir,
                config_watcher=OverridesWatcher(
                    args.config, args.overrides, poll_s=config.maintenance.overrides_poll_s
                ),
                registry=registry,
                frame_observer=(
                    _make_stream_observer(hub.get(source.id)) if hub is not None else None
                ),
            )

        return build

    supervisor = MultiCameraSupervisor(
        {source.id: factory_for(source) for source in config.sources},
        restart_delays_s=config.supervisor.restart_delays_s,
        max_restarts=config.supervisor.max_restarts,
        stale_after_s=config.supervisor.stale_frame_after_s,
        watchdog_interval_s=config.supervisor.watchdog_interval_s,
    )
    logger.info("%d kamera baslatiliyor: %s", len(supervisor.camera_ids), supervisor.camera_ids)
    try:
        new_events = supervisor.run()
    finally:
        for weights, stats in registry.batch_stats().items():
            logger.info(
                "Toplu cikarim %s: %d gecis, ortalama %.2f kare/gecis",
                weights, stats.batches, stats.mean_batch_size,
            )
        registry.close()
    for status in supervisor.statuses():
        logger.info(
            "Kamera %s: durum=%s, yeniden baslatma=%d (bekci %d), olay=%d%s",
            status.camera_id,
            status.state.value,
            status.restarts,
            status.stale_restarts,
            status.events_created,
            f", son hata={status.last_error}" if status.last_error else "",
        )
    logger.info("Toplam %d yeni olay olusturuldu.", len(new_events))
    return 0


def _run_full_pipeline(args: argparse.Namespace) -> int:
    if args.all_sources:
        return _run_all_sources(args)
    config = load_config(args.config, overrides_path=args.overrides)
    if not config.sources:
        raise SystemExit(f"{args.config} icinde hic kaynak tanimli degil")

    base_source = next(
        (s for s in config.sources if s.id == args.camera), config.sources[0]
    )
    source = SourceConfig(
        id=base_source.id,
        uri=args.source if args.source is not None else base_source.uri,
        max_fps=args.max_fps,
    )

    frame_observer = _build_stream_observer(args.stream_port) if args.stream_port else None

    pipeline = Pipeline.from_config(
        config=config,
        source=source,
        db_path=args.db,
        snapshot_dir=args.snapshot_dir,
        frame_observer=frame_observer,
        config_watcher=OverridesWatcher(
            args.config, args.overrides, poll_s=config.maintenance.overrides_poll_s
        ),
    )

    try:
        new_events = pipeline.run()
    except KeyboardInterrupt:
        logger.info("Kullanici tarafindan durduruldu.")
        return 0

    logger.info("Toplam %d yeni olay olusturuldu.", len(new_events))
    for event in new_events:
        logger.info(
            "- #%d %s (onem=%s, kamera=%s, track=%s, skor=%.2f)",
            event.id,
            event.event_type.value,
            event.severity.value,
            event.camera_id,
            event.track_ids,
            event.score,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    if args.db is not None:
        return _run_full_pipeline(args)
    return _run_debug_overlay(args)


if __name__ == "__main__":
    raise SystemExit(main())
