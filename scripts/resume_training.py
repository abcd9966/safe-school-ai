"""Ultralytics egitimini checkpoint'ten devam ettirirken, bu makinede
gozlemlenen bir ortam tuhafligina karsi korur: `run_in_background` ile
baslatilan tek bir komut bazen AYNI egitimi IKI AYRI python surecinde
(biri `.venv`, biri sistem python'u) ayni anda calistiriyor. Ikisi de
ayni 6GB GPU'yu/veri yukleyici havuzunu paylasmaya calisinca kaynak
baskisi olusuyor ve surec dis bir etkenle (muhtemelen bu baski yuzunden)
kesiliyor.

Bu script, egitim gercekten baslamadan once ATOMIK bir kilit dosyasi
(`os.O_CREAT | os.O_EXCL`, Windows'ta da atomik) almaya calisir. Ikinci
(gereksiz) kopya, kilidi alamayinca GPU/model/veri yukleyiciye hic
dokunmadan derhal cikar -- boylece hangi nedenle ikizlenirse ikizlensin,
gercekte sadece BIR egitim sureci calisir.

Eski (olu) bir surecin kilidi birakip gitmis olma ihtimaline karsi,
kilit dosyasindaki PID hala yasiyor mu diye `tasklist` ile kontrol edilir;
olu bir PID'e ait kilit otomatik temizlenip yeniden denenir.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
from pathlib import Path

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_LOCK_PATH = Path("data/raw/.training_lock")


def _pid_is_alive(pid: int) -> bool:
    """Windows'ta bir PID'in hala calisip calismadigini `tasklist` ile kontrol eder."""
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    )
    return str(pid) in result.stdout


def acquire_lock(lock_path: Path) -> bool:
    """Kilidi atomik olarak almaya calisir. Basarili olursa True, baska bir
    (hala yasayan) surec kilidi tutuyorsa False doner. Olu bir surecin
    kilidini otomatik temizleyip bir kez daha dener."""
    if lock_path.exists():
        try:
            existing_pid = int(lock_path.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            existing_pid = None
        if existing_pid is not None and _pid_is_alive(existing_pid):
            logger.warning(
                "Baska bir egitim sureci (PID %d) zaten calisiyor, bu kopya cikiyor.",
                existing_pid,
            )
            return False
        logger.info("Eski (olu) bir kilit dosyasi bulundu, temizleniyor.")
        lock_path.unlink(missing_ok=True)

    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        logger.warning("Baska bir surec kilidi tam bu sirada aldi, bu kopya cikiyor.")
        return False
    os.write(fd, str(os.getpid()).encode("utf-8"))
    os.close(fd)
    return True


def release_lock(lock_path: Path) -> None:
    lock_path.unlink(missing_ok=True)


def resume(last_weights_path: Path, workers: int | None = None) -> str:
    from ultralytics import YOLO

    model = YOLO(str(last_weights_path))
    train_kwargs = {"resume": True}
    if workers is not None:
        train_kwargs["workers"] = workers
    results = model.train(**train_kwargs)
    return str(results.save_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ultralytics egitimini checkpoint'ten devam ettirir; bu makinedeki "
            "surec-ikizlenme sorununa karsi kilit dosyasiyla korur."
        )
    )
    parser.add_argument("--weights", required=True, help="last.pt checkpoint yolu")
    parser.add_argument("--lock-path", default=str(DEFAULT_LOCK_PATH))
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "DataLoader worker sayisini resume sirasinda override eder (ultralytics "
            "bunu acikca bellek azaltma amacli resume-override listesinde listeler). "
            "Dusuk RAM'li makinelerde orijinal egitimdeki workers=8 degerini "
            "azaltmak icin kullanilir; verilmezse checkpoint'teki deger korunur."
        ),
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    lock_path = Path(args.lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    if not acquire_lock(lock_path):
        return 0

    try:
        save_dir = resume(Path(args.weights), workers=args.workers)
        logger.info("Egitim tamamlandi: %s", save_dir)
    finally:
        release_lock(lock_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
