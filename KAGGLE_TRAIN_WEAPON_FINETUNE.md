# Kaggle: weapon_m İnce Ayar (CCTV domain + zor negatifler)

Amaç: weapon_m katalogda iyi ama sahada (uzak/kalabalık) telefon/sopa gibi
nesneleri silah sanıyor (bkz. `PROFILE_RTX3050.md`). Bu ince ayar, **sıfırdan
değil weapon_m'den** başlayıp gerçek CCTV domaini + zor negatiflerle modeli
düzeltir. Sıfırdan eğitim yerine ince ayar: daha hızlı, zayıflığı doğrudan hedefler.

## Kaggle'a yüklenecek 3 dataset

| Dataset | İçerik | Not |
|---|---|---|
| `muhammedali324/weapon-dataset-full-v2` | Katalog (51k) | **Zaten yüklü** — weapon_m bununla eğitildi |
| `weapon-newdata` (yeni) | `data/raw/weapon_newdata.zip` (CCTV + zor negatif, ~1.6GB) | Bu repodan yükle |
| `weapon-m-weights` (yeni) | `runs/weapon/weapon_m/weights/best.pt` (~40MB) | İnce ayarın başlangıç ağırlığı |

> `weapon-newdata.zip` içinde `images/train,val` + `labels/train,val` var; Kaggle
> dataset olarak yüklerken "zip'i aç" seçeneğini işaretle (klasör yapısı korunsun).

---

## Tek blok (tek hücreye yapıştır)

```python
!pip -q install ultralytics

import shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO

# 1) Katalog + yeni veri + weapon_m agirligini otomatik bul
roots = [p.parent.parent for p in Path("/kaggle/input").rglob("images/train") if p.is_dir()]
roots = sorted(roots, key=lambda r: sum(1 for _ in (r / "images" / "train").iterdir()), reverse=True)
assert len(roots) >= 2, f"Hem katalog hem yeni veri gerekli, bulunan: {roots}"
CATALOG, NEWDATA = roots[0], roots[1]
WEIGHTS = next(Path("/kaggle/input").rglob("best.pt"), None)
assert WEIGHTS, "weapon_m best.pt bulunamadi (weapon-m-weights dataset'ini ekle)"
print("CATALOG =", CATALOG, "\nNEWDATA =", NEWDATA, "\nWEIGHTS =", WEIGHTS)

# 2) Iki dataset'i hizli diske (/tmp) birlestir
DST = Path("/tmp/weapon_ft")
for split in ("train", "val"):
    (DST / "images" / split).mkdir(parents=True, exist_ok=True)
    (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

def collect(src_root, prefix):
    pairs = []
    for split in ("train", "val"):
        img_dir = src_root / "images" / split
        if not img_dir.is_dir():
            continue
        for img in img_dir.iterdir():
            if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                pairs.append((img, src_root / "labels" / split / f"{img.stem}.txt", split, prefix))
    return pairs

tasks = collect(CATALOG, "cat") + collect(NEWDATA, "new")
print(len(tasks), "goruntu birlestiriliyor")

def cp(t):
    img, lbl, split, prefix = t
    shutil.copyfile(img, DST / "images" / split / f"{prefix}_{img.name}")
    dst_lbl = DST / "labels" / split / f"{prefix}_{img.stem}.txt"
    shutil.copyfile(lbl, dst_lbl) if lbl.exists() else dst_lbl.write_text("")  # bos = arka plan

t0 = time.time()
with ThreadPoolExecutor(64) as ex:
    list(ex.map(cp, tasks))
print(f"Birlestirme bitti: {time.time()-t0:.0f} sn")

# 3) data.yaml
Path("/kaggle/working/data.yaml").write_text(
    f"path: {DST}\ntrain: images/train\nval: images/val\n"
    "names:\n  0: handgun\n  1: long_gun\n  2: knife\n"
)

# 4) weapon_m'den ince ayar (sifirdan degil; dusuk lr ile)
model = YOLO(str(WEIGHTS))
model.train(
    data="/kaggle/working/data.yaml",
    epochs=50, imgsz=640, batch=32, device=[0, 1],
    lr0=0.003, warmup_epochs=2,
    workers=4, patience=20, time=11.5,
    project="/kaggle/working/runs", name="weapon_m_ft", exist_ok=True,
)
print("EN IYI:", "/kaggle/working/runs/weapon_m_ft/weights/best.pt")
```

---

## Alternatif: adım adım hücreler

### 1) Kurulum
```python
!pip -q install ultralytics
import ultralytics; ultralytics.checks()   # 2x T4 gorunmeli
```

### 2) Katalog + yeni veri + weapon_m ağırlığını bul
```python
from pathlib import Path

roots = [p.parent.parent for p in Path("/kaggle/input").rglob("images/train") if p.is_dir()]
# Katalogu (en cok goruntu) ve yeni veriyi ayirt et
roots = sorted(roots, key=lambda r: sum(1 for _ in (r / "images" / "train").iterdir()), reverse=True)
assert len(roots) >= 2, f"Hem katalog hem yeni veri gerekli, bulunan: {roots}"
CATALOG, NEWDATA = roots[0], roots[1]
print("CATALOG =", CATALOG)
print("NEWDATA =", NEWDATA)

WEIGHTS = next(Path("/kaggle/input").rglob("best.pt"), None)
assert WEIGHTS, "weapon_m best.pt bulunamadi (weapon-m-weights dataset'ini ekle)"
print("WEIGHTS =", WEIGHTS)
```

### 3) İki dataset'i hızlı diske (/tmp) birleştir
```python
import shutil, time
from concurrent.futures import ThreadPoolExecutor

DST = Path("/tmp/weapon_ft")
for split in ("train", "val"):
    (DST / "images" / split).mkdir(parents=True, exist_ok=True)
    (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

def collect(src_root, prefix):
    pairs = []
    for split in ("train", "val"):
        img_dir = src_root / "images" / split
        if not img_dir.is_dir():
            continue
        for img in img_dir.iterdir():
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            lbl = src_root / "labels" / split / f"{img.stem}.txt"
            pairs.append((img, lbl, split, prefix))
    return pairs

tasks = collect(CATALOG, "cat") + collect(NEWDATA, "new")
print(len(tasks), "goruntu birlestiriliyor")

def cp(t):
    img, lbl, split, prefix = t
    name = f"{prefix}_{img.name}"
    shutil.copyfile(img, DST / "images" / split / name)
    dst_lbl = DST / "labels" / split / f"{prefix}_{img.stem}.txt"
    if lbl.exists():
        shutil.copyfile(lbl, dst_lbl)
    else:
        dst_lbl.write_text("")  # etiketsiz = arka plan / zor negatif

t0 = time.time()
with ThreadPoolExecutor(64) as ex:
    list(ex.map(cp, tasks))
print(f"Bitti: {time.time()-t0:.0f} sn")

yaml_text = f"""path: {DST}
train: images/train
val: images/val
names:
  0: handgun
  1: long_gun
  2: knife
"""
Path("/kaggle/working/data.yaml").write_text(yaml_text)
print(yaml_text)
```

### 4) İnce ayar eğitimi (weapon_m'den)
```python
!yolo detect train \
  model={WEIGHTS} \
  data=/kaggle/working/data.yaml \
  epochs=50 imgsz=640 batch=32 device=0,1 \
  lr0=0.003 warmup_epochs=2 \
  workers=4 patience=20 time=11.5 \
  project=/kaggle/working/runs name=weapon_m_ft exist_ok=True
```

> `lr0=0.003` (varsayılan 0.01'den düşük): ince ayarda weapon_m bilgisini korur,
> sıfırdan eğitim gibi bozmaz. `epochs=50` + `patience=20`: erken durur. `time=11.5`
> Kaggle oturum sınırına karşı güvenlik.

### 5) En iyi ağırlığı indir
```python
from IPython.display import FileLink
best = "/kaggle/working/runs/weapon_m_ft/weights/best.pt"
print(best); FileLink(best)
```

---

## Eğitimden sonra (yerelde)

İnce-ayarlı `best.pt`'yi indirip kapıyı yeniden ölç:

```bash
# zor negatif FP (hedef: dusuk)
python scripts/evaluate_weapon_hard_negatives.py --images data/hard_negatives \
    --weapon-weights <indirilen_best.pt> --device cuda

# recall x conf: runs/weapon_m_ft/BoxR_curve.png + val sonuclari
```

Hedef: `recall ≥ %85 ∧ zor negatif FP ≈ 0` ortak bir conf eşiğinde. Tutarsa
`configs` örneğinde `detectors.weapon.model_weights`'i bu ağırlığa ayarlayıp
giriş kamerasında pilotla. Tutmazsa: FP'nin kaldığı kategoriye (zor negatif
değerlendirmesinden) hedefli veri ekleyip tekrarla (hard-negative mining döngüsü).
