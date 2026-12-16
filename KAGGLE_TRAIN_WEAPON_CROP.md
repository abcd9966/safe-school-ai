# WEAPON kırpıntı-domaini (hand-crop) tam eğitim — Kaggle T4×2

> Amaç: `weapon_m best.pt`'yi **el-kırpıntısı domaininde** ince-ayarlayıp
> gate'i geçmek. Sinyal koşusu (6 epoch, 16k alt küme) negatif-kırpıntı yanlış
> alarmını @0.50 **%53 → %5.0**'e düşürdü; bu tam koşu recall–FP eğrisini
> hedefin üstüne itmek içindir. Kök neden ve yöntem: `CLAUDE.md` Bölüm 2.1
> "Eğitim stratejisi".

## 1. Yüklenecek Kaggle dataset'leri

| Dataset (öneri slug) | Kaynak dosya (yerel) | Kaggle'da açılınca |
|---|---|---|
| `weapon-handcrops` | `data/raw/weapon_handcrops_kaggle.zip` (~1.8 GB) | `/kaggle/input/weapon-handcrops/images/` + `/labels/` |
| `weapon-m-base` | `data/raw/weapon_m_best.pt` (38.6 MB) | `/kaggle/input/weapon-m-base/weapon_m_best.pt` |

Kaggle zip'i otomatik açar; zip kökünde `images/` ve `labels/` olduğundan yapı
yukarıdaki gibi olur. Notebook ayarları: **GPU T4 ×2**, Internet açık (ilk
ultralytics kurulumu için).

> Not: Katalog dataset'i (`weapon-dataset-full-v2`) bu koşuda **gerekmez** —
> kırpıntı seti zaten CCTV + full_v2 + Sohas + okul-bahçesinden madenlenmiş
> kırpıntıları içeriyor.

## 2. Tek-hücre notebook (kopyala-yapıştır)

```python
!pip install -q -U ultralytics   # Kaggle imajinda yoksa/eskiyse

import re, random, glob
from pathlib import Path

# ----- 0. Yollar (otomatik bul -- dataset slug'i ne olursa olsun calisir) -----
import os
WORK = "/kaggle/working"

# Icinde en cok .jpg olan 'images' klasorunu bul (handcrops dataset'i)
_img_cands = [c for c in glob.glob("/kaggle/input/**/images", recursive=True) if os.path.isdir(c)]
_img_cands.sort(key=lambda c: len(os.listdir(c)), reverse=True)
IMG_DIR = _img_cands[0] if _img_cands else None

# Ilk .pt dosyasini bul (base model)
_pts = glob.glob("/kaggle/input/**/*.pt", recursive=True)
BASE = _pts[0] if _pts else None

print("IMG_DIR:", IMG_DIR)
print("BASE   :", BASE)
assert IMG_DIR, "images/ klasoru bulunamadi! weapon-handcrops dataset'i attach edildi mi, zip tam yuklendi mi?"
assert BASE, ".pt bulunamadi! weapon_m_best.pt dataset'i attach edildi mi?"

# ----- 1. Sızıntısız (kaynak-kare bazlı) train/val split -----
# Kırpıntı adı: <kaynak_stem>_<left|right>_<10hex>.jpg  -> kaynak kareye grupla
CROP_SUFFIX = re.compile(r"_(left|right)_[0-9a-f]{10}$")
def source_stem(stem): return CROP_SUFFIX.sub("", stem)

imgs = [p for p in glob.glob(f"{IMG_DIR}/*") if p.lower().endswith((".jpg",".jpeg",".png"))]
groups = {}
for p in imgs:
    groups.setdefault(source_stem(Path(p).stem), []).append(p)
keys = sorted(groups); random.Random(42).shuffle(keys)
n_val = int(len(keys) * 0.1)
val_keys = set(keys[:n_val])
train = [p for k in keys if k not in val_keys for p in groups[k]]
val   = [p for k in keys if k in val_keys     for p in groups[k]]
print(f"kaynak grup {len(keys)} | train {len(train)} | val {len(val)}")

Path(f"{WORK}/train.txt").write_text("\n".join(sorted(train)) + "\n")
Path(f"{WORK}/val.txt").write_text("\n".join(sorted(val)) + "\n")
Path(f"{WORK}/data.yaml").write_text(
    f"path: {WORK}\ntrain: train.txt\nval: val.txt\n"
    "names:\n  0: handgun\n  1: long_gun\n  2: knife\n")
print(Path(f"{WORK}/data.yaml").read_text())

# ----- 2. İnce-ayar (weapon_m best.pt -> kırpıntı domaini) -----
from ultralytics import YOLO
model = YOLO(BASE)
model.train(
    data=f"{WORK}/data.yaml",
    epochs=50,          # patience ile: plato olunca erken durabilir
    imgsz=640,          # çıkarım da 640 (weapon_detector.predict varsayılanı)
    batch=32,           # T4×2: 16/GPU
    device=[0, 1],
    lr0=0.003,          # ince-ayar
    patience=15,        # 15 epoch iyileşme yoksa dur
    save_period=10,     # her 10 epoch'ta checkpoint (12s limit keserse kurtarır)
    cache="ram",        # ZORUNLU: /kaggle/input bagli diski 92k kucuk dosyada
                        # felaket yavas (~0.1 MB/s). İlk epoch ~1GB'i RAM'e alir,
                        # sonraki epoch'lar RAM'den -> cok hizli. Yoksa 12s'e sigmaz.
    project=f"{WORK}/runs", name="weapon_m_crop_full",
    exist_ok=True, verbose=True,
    # not: /kaggle/input read-only -> "labels.cache not writeable" uyarisi
    #       NORMAL ve zararsiz; egitim devam eder.
)
print("TRAIN DONE")

# ⚠️ KAGGLE 12 SAAT LİMİTİ: ilk epoch bitince süresine bak.
#   epoch_suresi × 50 > ~11 saat ise oturum ortada kesilir. O durumda:
#     - imgsz=512'ye düşür (önemli ölçüde hızlanır, recall'a etkisi küçük).
#   save_period=10 sayesinde kesilse bile son last.pt indirilip devam ettirilebilir
#   (YOLO(last.pt).train(..., resume=True)).
```

## 3. Held-out değerlendirme + indirme (ikinci hücre)

```python
import cv2
from pathlib import Path
from ultralytics import YOLO

W = "/kaggle/working/runs/weapon_m_crop_full/weights/best.pt"
val = [l for l in Path("/kaggle/working/val.txt").read_text().splitlines() if l.strip()]
def is_pos(p):
    lf = p.replace("/images/","/labels/").rsplit(".",1)[0] + ".txt"
    return Path(lf).is_file() and bool(Path(lf).read_text().strip())
pos = [p for p in val if is_pos(p)]
neg = [p for p in val if not is_pos(p)]
print(f"val POZ {len(pos)} | NEG {len(neg)}")

m = YOLO(W)
def maxconf(p):
    r = m.predict(cv2.imread(p), conf=0.05, verbose=False)[0]
    return 0.0 if r.boxes is None or len(r.boxes)==0 else float(max(b.conf[0] for b in r.boxes))
neg_mc = [maxconf(p) for p in neg]
pos_mc = [maxconf(p) for p in pos]

print(f"{'esik':>5} | {'NEG FP':>7} | {'POZ recall':>10}")
for t in (0.25,0.40,0.50,0.60,0.70,0.80):
    fp  = sum(1 for m_ in neg_mc if m_>=t)/len(neg_mc)
    rec = sum(1 for m_ in pos_mc if m_>=t)/len(pos_mc)
    flag = "  <-- HEDEF" if (rec>=0.85 and fp<=0.05) else ""
    print(f"{t:>5.2f} | {fp:>6.1%} | {rec:>9.1%}{flag}")

# best.pt'yi indir: Kaggle output panelinden weapon_m_crop_full/weights/best.pt
```

## 4. Sonra (yerelde)
- `best.pt`'yi indir → `runsweapon_crop/weapon_m_crop_full/weights/` altına koy.
- Yerelde tam held-out eval: `python scripts/evaluate_weapon_crop_val.py --val data/raw/weapon_handcrops/val.txt --weapon-weights <best.pt> --device cuda`
- Eğer bir eşik **recall≥%85 ∧ FP≤%5**'i sağlıyorsa: `configs/default.yaml` →
  `detectors.weapon.model_weights: <best.pt>` ve `detectors.weapon.conf: <eşik>`.
  Sağlamıyorsa modül `null` (kapalı) kalır — dürüst "değerlendirildi, henüz hazır değil" hikâyesi.

## 5. İyileştirme seçenekleri (ilk tam koşu hedefi tutturmazsa)
- **Sınıf dengesizliği:** handgun ~34k kutu vs long_gun ~7.8k / knife ~6.3k.
  Az temsil edilen sınıfların recall'ı düşükse: handgun kırpıntılarını alt-örnekle
  (madenciyi handgun kaynaklarında seyreltilmiş çalıştır) veya long_gun/knife
  kaynaklarını çoğalt.
- **imgsz 640 → 800:** küçük silahlarda recall'ı artırabilir (T4'te batch düşür).
- **Daha çok epoch / düşük lr:** platoya bak (`results.png`).
- **k-of-n farkındalıklı gate:** kırpıntı-recall bir alt sınır; sahada 2 el ×
  çok kare × `alerts` zamansal doğrulaması recall'ı toparlar, FP'yi düşürür.
```
