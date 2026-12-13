"""Kaggle dosya adi kisitlamalari icin guvenli isim temizligi yapip yeni zip uretir.

Gorsel ve etiket dosyaları ayni kurala gore yeniden adlandirildigi icin YOLO eslesmesi bozulmaz.
.cache dosyalari (eski yollari icerdigi icin) atlanir; YOLO bunlari yeniden olusturur."""
import re
import sys
import zipfile
from collections import Counter

src = sys.argv[1] if len(sys.argv) > 1 else r"data\raw\weapon_dataset_full_v2.zip"
dst = sys.argv[2] if len(sys.argv) > 2 else r"data\raw\weapon_dataset_full_v2_kaggle.zip"


def clean(part: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._\-]", "_", part)
    return re.sub(r"_+", "_", s)


zin = zipfile.ZipFile(src)
mapping = {}
for info in zin.infolist():
    name = info.filename
    if info.is_dir() or name.endswith(".cache"):
        continue
    mapping[name] = "/".join(clean(p) for p in name.split("/"))

dups = [k for k, v in Counter(mapping.values()).items() if v > 1]
if dups:
    sys.exit(f"Çakışma var ({len(dups)}): {dups[:10]}")

renamed = sum(1 for k, v in mapping.items() if k != v)
with zipfile.ZipFile(dst, "w", allowZip64=True) as zout:
    for i, (old, new) in enumerate(mapping.items(), 1):
        comp = (
            zipfile.ZIP_STORED
            if new.lower().endswith((".jpg", ".jpeg", ".png"))
            else zipfile.ZIP_DEFLATED
        )
        data = zin.read(old)
        if new.endswith("data.yaml"):
            # Windows'a ozel 'path:' satirini kaldir; Ultralytics yaml klasorunu kok kabul eder.
            lines = data.decode("utf-8").replace("\r", "").split("\n")
            filtered = [line for line in lines if not line.startswith("path:")]
            data = ("\n".join(filtered).strip() + "\n").encode("utf-8")
        zout.writestr(
            zipfile.ZipInfo(new, date_time=zin.getinfo(old).date_time), data, compress_type=comp
        )
        if i % 20000 == 0:
            print(f"{i}/{len(mapping)}")

print(f"Tamam: {len(mapping)} dosya yazıldı, {renamed} dosya yeniden adlandırıldı -> {dst}")
