# WEAPON kırpıntı-domaini (hand-crop) tam eğitim — Kaggle T4×2

> **SONUÇ (2026-12-17):** 26/50 epoch'ta Kaggle 12 saat limitiyle durdu
> (~1.536 sn/epoch), metrikler hâlâ yükseliyordu. Held-out 10.345 kırpıntıda
> eşik **0,36: recall %86,0 / yanlış alarm %4,7** → kırpıntı-düzeyi hedef
> (recall≥%85 ∧ FP≤%5) **sağlandı** (0,34–0,38 aralığı). Model:
> `runs/weapon_crop_full/best.pt`. Olay düzeyi (video) testi henüz yapılmadı.
> Kaldığı yerden devam için bkz. Bölüm 2b.
>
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

# ----- 0b. Veriyi /kaggle/input'tan yerel diske kopyala (ZORUNLU) -----
# /kaggle/input bagli diski 92k kucuk dosyada ~0.1 MB/s -> egitim baslamiyor gibi
# gorunur. cache="ram" COZUM DEGIL: kirpintilar imgsz=640'a buyutulerek
# saklanir -> ~92k x 1.2 MB = ~113 GB RAM (Kaggle'da ~30 GB var).
# Cozum: 32 thread ile /tmp'ye kopyala (birkac dakika), cache=False.
import shutil
from concurrent.futures import ThreadPoolExecutor
LOCAL = "/tmp/hc"
LBL_DIR = str(Path(IMG_DIR).parent / "labels")
for sub in ("images", "labels"):
    os.makedirs(f"{LOCAL}/{sub}", exist_ok=True)
def _cp(args):
    src, dst = args
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)
jobs = [(f"{IMG_DIR}/{n}", f"{LOCAL}/images/{n}") for n in os.listdir(IMG_DIR)]
jobs += [(f"{LBL_DIR}/{n}", f"{LOCAL}/labels/{n}") for n in os.listdir(LBL_DIR)]
with ThreadPoolExecutor(32) as ex:
    list(ex.map(_cp, jobs))
IMG_DIR = f"{LOCAL}/images"
print("kopyalandi:", len(os.listdir(IMG_DIR)), "goruntu ->", IMG_DIR)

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
    cache=False,        # veri /tmp'de (yerel disk); cache="ram" ~113 GB ister -> OOM
    project=f"{WORK}/runs", name="weapon_m_crop_full",
    exist_ok=True, verbose=True,
    # not: /kaggle/input read-only -> "labels.cache not writeable" uyarisi
    #       NORMAL ve zararsiz; egitim devam eder.
)
print("TRAIN DONE")

# ⚠️ KAGGLE 12 SAAT LİMİTİ: ölçülen ~1.536 sn/epoch -> 12 saatte ~26 epoch.
#   50 epoch tek oturuma sığmaz; Bölüm 2b ile kaldığı yerden devam ettir.
```

## 2b. Kaldığı yerden devam (ikinci 12 saatlik oturum)

İlk oturumun `runs/weapon_m_crop_full/weights/last.pt` dosyasını (optimizer
durumu içinde) yeni bir Kaggle dataset'i olarak yükle (ör. `weapon-crop-last`).
`resume=True`, `last.pt` içindeki argümanları (data yolu, epoch sayısı,
`/tmp/hc` yolları) aynen kullanır; bu yüzden **önce Hücre 0, 0b ve 1'i aynen
çalıştır** (aynı seed → aynı split, aynı `/kaggle/working/data.yaml`), sonra:

```python
import glob, shutil
from ultralytics import YOLO
LAST = [p for p in glob.glob("/kaggle/input/**/last.pt", recursive=True)][0]
RUN = "/kaggle/working/runs/weapon_m_crop_full/weights"
os.makedirs(RUN, exist_ok=True)
shutil.copy(LAST, f"{RUN}/last.pt")   # resume, kendi run klasöründe yazabilmeli
YOLO(f"{RUN}/last.pt").train(resume=True)
```

> Not: Hücre 0'daki `BASE` araması ilk bulduğu `.pt`'yi alır; resume oturumunda
> base dataset'ini ekleme ya da `BASE`'i yok say (resume onu kullanmaz).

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
- `best.pt`'yi indir → `runs/weapon_crop_full/best.pt` olarak koy.
- **Kaggle'ın val listesini kullan:** Kaggle split'i yerel `val.txt`'den farklıdır
  (yerel val kırpıntılarının bir kısmı Kaggle'da train'deydi → kontamine).
  İndirilen `val.txt`'deki adlar Kaggle için temizlenmiş (`[^A-Za-z0-9._-]`→`_`)
  olduğundan yerel dosyalara aynı kuralla eşlenir →
  `data/raw/weapon_handcrops/val_kaggle.txt` (10.345 / 0 eksik).
- Yerelde held-out eval:
  `python scripts/evaluate_weapon_crop_val.py --val data/raw/weapon_handcrops/val_kaggle.txt --weapon-weights runs/weapon_crop_full/best.pt --device cuda --thresholds 0.25 0.30 0.34 0.36 0.38 0.40 0.50`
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
