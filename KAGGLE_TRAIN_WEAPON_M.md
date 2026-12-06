# Kaggle'da WEAPON eğitimi — yolo11m, 2× T4, imgsz 640

Yerel RTX 3050'deki bellek/süreç/WiFi sorunlarını tamamen aşmak için eğitim
Kaggle'ın **GPU T4×2** ortamında yapılır. **TPU KULLANMA** — Ultralytics YOLO
TPU'da eğitimi desteklemez, instance'ın CPU'suna düşer.

## 0. Notebook ayarları
- Settings → Accelerator → **GPU T4 x2**
- Settings → Internet → **On** (pip install + model ağırlığı indirmek için)

## 1. Veri setini Kaggle'a yükle (tek seferlik)

Yerel makinede, bölünmüş veri seti zaten hazır:
`data/raw/weapon_dataset_full_v2/` (images/train|val|test + labels/train|val|test).

Zip'le:
```bash
cd "C:/Users/<kullanici>/Desktop/SI School Security/data/raw"
# Git Bash veya 7-zip ile
zip -r weapon_dataset_full_v2.zip weapon_dataset_full_v2 -x "*.cache"
```
Sonra kaggle.com → **Datasets → New Dataset** → zip'i yükle. Dataset adını
(slug) not al, örn. `weapon-dataset-full-v2`. Notebook'a
**Add Input → Datasets** ile ekle; `/kaggle/input/weapon-dataset-full-v2/...`
altında görünür.

## 2. Kurulum hücresi
```python
!pip -q install ultralytics
import ultralytics; ultralytics.checks()   # 2x T4 görünmeli
```

## 3. data.yaml'ı Kaggle yoluna göre yaz
`/kaggle/input` salt-okunur olduğu için yeni data.yaml'ı `/kaggle/working`e yazarız.
DATA_ROOT'u kendi dataset slug'ına göre düzelt.
```python
from pathlib import Path
# NOT: unzip sonrası gerçek klasör yolunu kontrol et (ls ile)
DATA_ROOT = "/kaggle/input/weapon-dataset-full-v2/weapon_dataset_full_v2"
import os; print(os.listdir(DATA_ROOT))   # images/ labels/ görmeli

yaml_text = f"""path: {DATA_ROOT}
train: images/train
val: images/val
test: images/test
names:
  0: handgun
  1: long_gun
  2: knife
"""
Path("/kaggle/working/data.yaml").write_text(yaml_text)
print(yaml_text)
```

## 4. Eğitim (yolo11m, 2× T4 DDP, imgsz 640)
Çoklu-GPU (DDP) notebook içinde en güvenilir CLI ile çalışır:
```python
!yolo detect train \
  model=yolo11m.pt \
  data=/kaggle/working/data.yaml \
  epochs=100 imgsz=640 batch=32 device=0,1 \
  workers=8 patience=50 \
  project=/kaggle/working/runs name=weapon_m
```
- `batch=32` → GPU başına 16. **CUDA OOM alırsan `batch=16` yap** (8/GPU, güvenli).
- Her epoch sonunda `runs/weapon_m/weights/last.pt` + `best.pt` kaydedilir.

## 5. Oturum sınırı (12 saat) — devam ettirme
yolo11m@640, 100 epoch 2×T4'te tek 12 saatlik oturuma SIĞMAYABİLİR. Sığmazsa:
1. Notebook'u **Save Version** yap (working dizini çıktı olarak saklanır).
2. Yeni oturumda, önceki sürümün çıktısını (veya working'i) ekle ve devam ettir:
```python
!yolo detect train resume model=/kaggle/working/runs/weapon_m/weights/last.pt
```
`resume` aynı veri/LR takvimini sürdürür; sıfır kayıp.

## 6. Bitişte — TEST setinde sınıf bazında ölçüm (asıl hüküm)
```python
from ultralytics import YOLO
m = YOLO("/kaggle/working/runs/weapon_m/weights/best.pt")
r = m.val(data="/kaggle/working/data.yaml", split="test", imgsz=640, device=0)
names = m.names
print("GENEL  P=%.3f R=%.3f mAP50=%.3f mAP50-95=%.3f" %
      (r.box.mp, r.box.mr, r.box.map50, r.box.map))
for i, c in enumerate(r.box.ap_class_index):
    p, rc, ap50, ap = r.box.class_result(i)
    print("%-9s P=%.3f R=%.3f mAP50=%.3f mAP50-95=%.3f" %
          (names[int(c)], p, rc, ap50, ap))
```

## 7. Ağırlıkları indir
Notebook çıktısından `runs/weapon_m/weights/best.pt`'yi indir, yerelde
`runs/detect/` altına koyup `scripts/` ile kullan.

## Karşılaştırma zemini (yerel nano taban çizgisi, aynı test mantığı)
- yolo11n @320, 73k: GENEL P=0.893 R=0.789 mAP50=0.846 | handgun R=0.717
- Hedef (CLAUDE.md 2.1): P≥0.90, R≥0.85
- Bu koşuda model (m) VE çözünürlük (640) birlikte değişti → "en iyi atış",
  izole kıyas değil.
