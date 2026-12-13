# Kaggle'da SMOKE_FIRE eğitimi — yolo11m, 2× T4, imgsz 640

Yerel makinedeki hız/bellek sınırlarını aşmak için **FASDD_CV** (95.314 görsel, `0: smoke`, `1: fire`) eğitimi Kaggle'ın **GPU T4×2** ortamında yapılır. **TPU KULLANMA** — Ultralytics YOLO TPU'da eğitimi desteklemez, CPU'ya düşer.

## 0. Notebook ayarları
- Settings → Accelerator → **GPU T4 x2**
- Settings → Internet → **On** (pip install + model ağırlığı indirmek için)

## 1. Veri setini Kaggle'a yükle (tek seferlik)

Yerel makinede bölünmüş ve Kaggle uyumlu zip hazır:
`C:\Users\<kullanici>\Desktop\SI School Security\data\raw\fasdd_cv_kaggle.zip`
(70% train / 15% val / 15% test, `seed=42`; sınıf sırası `0: smoke, 1: fire`).

Kaggle → **Datasets → New Dataset** → `fasdd_cv_kaggle.zip` dosyasını yükle.
Notebook'a **Add Input → Datasets** ile ekle.

## 2. Kurulum hücresi
```python
!pip -q install ultralytics
import torch, ultralytics
ultralytics.checks()
assert torch.cuda.device_count() == 2, f"2x T4 bekleniyordu, bulunan: {torch.cuda.device_count()}"
```

## 3. Veriyi yerel diske (`/tmp`) paralel kopyala + `data.yaml` yaz

`/kaggle/input` salt-okunur ve ağ dosya sistemi olduğu için doğrudan oradan okumak tarama/eğitim hızını ~13 it/s'ye düşürür. Önce `/tmp/fasdd_cv` altına 64 iş parçacığıyla kopyalayıp (`/tmp` hızlı yerel disktir, ~3–3.5 dk sürer) `data.yaml` dosyasını `/kaggle/working/data.yaml` olarak yazarız.

```python
import shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# /kaggle/input altındaki fasdd_cv kökünü otomatik bul
cands = [p.parent.parent for p in Path("/kaggle/input").rglob("images/train") if p.is_dir()]
print(cands)
assert cands, "images/train bulunamadı — sağ paneldeki dataset'i kontrol et"
SRC = cands[0]
DST = Path("/tmp/fasdd_cv")

files = [p for p in SRC.rglob("*") if p.is_file() and p.suffix != ".cache"]
print(len(files), "dosya")

def cp(p):
    d = DST / p.relative_to(SRC)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, d)

t = time.time()
with ThreadPoolExecutor(64) as ex:
    for i, _ in enumerate(ex.map(cp, files), 1):
        if i % 20000 == 0:
            print(f"{i}/{len(files)}  {i/(time.time()-t):.0f} dosya/sn")
print(f"Bitti: {time.time()-t:.0f} sn")

yaml_text = f"""path: {DST}
train: images/train
val: images/val
test: images/test
names:
  0: smoke
  1: fire
"""
Path("/kaggle/working/data.yaml").write_text(yaml_text)
print(yaml_text)
```

## 4. Eğitim (yolo11m, 2× T4 DDP, imgsz 640)

- `workers=4`: Kaggle makinesinde 4 CPU bulunduğu için 4 kullanılır.
- `time=11.5`: 12 saatlik oturum sınırına takılmadan eğitimi temiz şekilde sonlandırıp `best.pt` ve `last.pt` kaydeder (~28–31 epoch).
- **CUDA OOM alırsan `batch=16` yap.**

```python
!yolo detect train \
  model=yolo11m.pt \
  data=/kaggle/working/data.yaml \
  epochs=100 imgsz=640 batch=32 device=0,1 \
  workers=4 patience=50 time=11.5 \
  project=/kaggle/working/runs name=smoke_fire_m exist_ok=True
```

> [!IMPORTANT]
> Kısa bir kontrol sonrası (ilk taramanın hızlı bittiğini ve epoch ilerlemesinin başladığını görünce) hücreyi durdurup **Save Version → Save & Run All (Commit)** ile arka planda çalıştır. Ardından etkileşimli oturumu (**Stop session**) kapatarak haftalık GPU kotanı koru.

## 5. 11,5 saat sonrası devam etmek gerekirse

Eğitim bitince `runs/smoke_fire_m/results.csv` dosyasındaki mAP eğrisini incele:
- Eğri düzleşmişse eğitim yeterlidir.
- Eğri hâlâ belirgin şekilde yükseliyorsa, `time=11.5` LR takvimini tamamlamış sayıldığı için `resume` yerine **`best.pt` üzerinden düşük öğrenme hızıyla ince ayar** başlat:
```python
!yolo detect train \
  model=/kaggle/input/<onceki-output>/runs/smoke_fire_m/weights/best.pt \
  data=/kaggle/working/data.yaml \
  epochs=30 lr0=0.002 imgsz=640 batch=32 device=0,1 \
  workers=4 patience=20 time=11.5 \
  project=/kaggle/working/runs name=smoke_fire_m_ft exist_ok=True
```

## 6. Bitişte — TEST setinde sınıf bazında ölçüm (Commit son hücresi)

Bu hücreyi notebook'un en sonuna eklersen Commit modunda eğitim biter bitmez otomatik çalışır:
```python
from ultralytics import YOLO

m = YOLO("/kaggle/working/runs/smoke_fire_m/weights/best.pt")
r = m.val(data="/kaggle/working/data.yaml", split="test", imgsz=640, device=0)
names = m.names
print("GENEL  P=%.3f R=%.3f mAP50=%.3f mAP50-95=%.3f" %
      (r.box.mp, r.box.mr, r.box.map50, r.box.map))
for i, c in enumerate(r.box.ap_class_index):
    p, rc, ap50, ap = r.box.class_result(i)
    print("%-9s P=%.3f R=%.3f mAP50=%.3f mAP50-95=%.3f" %
          (names[int(c)], p, rc, ap50, ap))
```

## 7. Ağırlıkları indir ve hedefler
- Sürümün **Output** sekmesinden `runs/smoke_fire_m/weights/best.pt` ve `results.csv` dosyalarını indir.
- Yerelde `runs/detect/` altına koy.
- Hedef (CLAUDE.md 2.1): **Precision ≥ 0.90**, **Recall ≥ 0.85** (`smoke=0`, `fire=1`).
