# Kaggle'da İskelet Dizisi Tabanlı `FIGHT` Doğrulayıcısı Eğitimi (RWF-2000)

Bu rehber, **yalnızca 17 COCO keypoint ve bbox geometrisi** kullanan (piksel veya
yüz görmeyen) ikinci aşama `PoseFightNet` (1D-CNN + BiGRU) kavga doğrulama
modelini **RWF-2000** veri seti üzerinde eğitmek içindir (`CLAUDE.md` Bölüm 10
ve 12.3).

> **Önemli:** İndirmeden önce Kaggle/GitHub üzerindeki RWF-2000 lisans şartlarını
> kontrol et (akademik/prototip kullanım içindir). Çıkarılan `.npz` dosyası
> yalnızca normalize iskelet koordinatları içerir; hiçbir video karesi saklamaz.

## 0. Notebook Ayarları
- **Accelerator:** GPU T4 (pose çıkarımı çok hızlı olur; tek T4 yeterlidir)
- **Internet:** On (`ultralytics` + proje kurulumu için)

## 1. Veri Seti ve Repo Hazırlığı
Kaggle notebook'una RWF-2000 dataset'ini (ör. `train/Fight`, `train/NonFight`,
`val/Fight`, `val/NonFight` yapısında) ekle ve projeyi klonla / yükle:

```python
!pip -q install ultralytics pydantic pyyaml
```

## 2. Videolardan Anonim İskelet Dizilerini Çıkar
```bash
python scripts/extract_fight_poses.py \
  --dataset-dir /kaggle/input/rwf2000/RWF-2000 \
  --output /kaggle/working/rwf2000_poses.npz \
  --pose-weights yolo11n-pose.pt \
  --device cuda --fps 15 --seq-len 24 --stride 12
```
- 2000 video (5 sn @ 15 FPS ≈ 75 kare) tek T4 üzerinde yaklaşık 20–35 dk sürer.
- Çıktı: `/kaggle/working/rwf2000_poses.npz` (sadece sayılar, birkaç on MB).

## 3. `PoseFightNet` Eğitimi (1D-CNN + BiGRU)
```bash
python scripts/train_fight_pose.py \
  --data /kaggle/working/rwf2000_poses.npz \
  --output /kaggle/working/fight_pose_best.pt \
  --epochs 60 --batch-size 64 --lr 1e-3 --hidden-dim 64 --device cuda
```
- Eğitim birkaç dakika sürer.
- Video seviyesindeki `val` metriklerini (`CLAUDE.md` Bölüm 9 hedefi:
  **FIGHT recall ≥ %75, precision ≥ %70**) kontrol et.

## 4. Ağırlıkları Yerelde Etkinleştir
1. Kaggle çıktısından `fight_pose_best.pt` dosyasını indirip yerel projede
   `runs/fight_pose/best.pt` konumuna koy.
2. `configs/default.yaml` içinde `detectors.fight` altına yolu yaz:
```yaml
detectors:
  fight:
    ...
    verifier_weights: runs/fight_pose/best.pt
    verifier_threshold: 0.5
```
`verifier_weights: null` iken modül kapalı kalır; ağırlık verildiğinde yalnızca
kural tabanlı ön filtreyi geçen adaylar üzerinde çalışarak el sallama / oyun
kaynaklı yanlış alarmları eler.
