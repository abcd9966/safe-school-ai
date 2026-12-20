# RTX 3050 FPS / VRAM Profili

RTX 3050 6GB Laptop GPU (CUDA) üzerinde `scripts/profile_fps_vram.py` ile ölçülmüştür.
Sentetik (rastgele) 640x640 kareler, 50 ölçüm + 10 ısınma karesi. Gerçek görüntü
kullanılmamıştır (CLAUDE.md gizlilik ilkesi).

> Ölçümü yeniden üretmek için:
> ```
> python scripts/profile_fps_vram.py --weights <agirlik.pt> --device cuda --imgsz 640
> ```

## Uçtan uca hız (gerçek video, `scripts/benchmark_fps.py`, 2026-12-18)

Kareler `data/samples/fall.mp4`'ten (640×480, 1 kişi) doğrudan okunur; ilk 10
kare (ısınma) hariç, cProfile yok, kaynak `max_fps` sınırı yok.

| Yapılandırma | Cihaz | ms/kare | FPS |
|---|---|---:|---:|
| Varsayılan (poz + araç) | dizüstü CPU | 82,5 | **12,1** |
| Varsayılan (poz + araç) | RTX 3050 | 20,1 | **49,8** |
| Dört model (poz + silah + araç + duman/alev) | RTX 3050 | 80,3 | **12,5** |

Dört model açıkken modül payları: poz+takip 10,7 ms, silah 41,2 ms (2 el
kırpıntısı × ~20 ms, imgsz 640), araç 9,5 ms, duman/alev 18,3 ms.
Önceki "~9,4 FPS" değeri `profile_pipeline.py`'den geliyordu ve cProfile ek
yükü + ilk karedeki model ısınmasını içerdiği için gerçek hızı yansıtmıyordu.

**Optimizasyon notu (uygulanmadı):** silah kırpıntılarını tek `predict`
çağrısında toplu işlemek hız kazandırmadı (50,4 → 49,9 ms); FP16 ise ~%40
hızlandırdı (50 → 30 ms). FP16'ya geçilirse eşik taraması
(`evaluate_weapon_crop_val.py`) FP16 ile yeniden yapılmalıdır.

## Sonuçlar (640px, CUDA)

| Model | Ağırlık | FPS | Gecikme ort. | Yerleşik VRAM | Çıkarım piki | Toplam pik |
|---|---|---:|---:|---:|---:|---:|
| Poz (nano, her zaman açık) | `yolo11n-pose.pt` | ~85–103 | ~10 ms | 43 MB | 67 MB | 110 MB |
| Nesne/araç (COCO) | `yolo11n.pt` | ~110 | ~9 ms | ~43 MB | ~66 MB | ~110 MB |
| Smoke/fire (yolo11m) | `smoke_fire_m_v2/best.pt` | ~38 | ~26 ms | 109 MB | 189 MB | 298 MB |
| Weapon (yolo11m) @640 | `runs/weapon/weapon_m/best.pt` | ~40 | ~25 ms | 109 MB | 189 MB | 298 MB |
| Weapon (yolo11m) @320 | `runs/weapon/weapon_m/best.pt` | ~98 | ~10 ms | — | — | 238 MB |

**Yorum:**
- Her model CLAUDE.md Bölüm 9 hedefini (≥10 FPS) RTX 3050'de rahatça geçer.
- VRAM 6 GB'a göre çok düşük; poz + nesne + smoke_fire + weapon modelleri
  **eş zamanlı** yüklendiğinde toplam yerleşik ~370 MB, çıkarım pikleriyle <1.5 GB
  kalır — 6 GB'a rahat sığar.
- Çıkarım VRAM'i tek kare (batch=1) içindir; çoklu kamera paralel çalıştırılırsa
  pik bununla ölçekler.

### WEAPON gerçek çalışma maliyeti (önemli nüans)

Weapon dedektörü tam kareyi değil, **kişi başına el kırpıntılarını** tarar
(`extract_hand_crops`, ~2 bilek/kişi). Yani gecikme = *kişi sayısı × kırpıntı-başı
çıkarım*. Kırpıntı küçük olduğu için 320px ölçümü (~10 ms/kırpıntı) daha gerçekçidir:
- Giriş kamerası/turnike (yakın, ~2–3 kişi → 4–6 kırpıntı): ~40–60 ms ≈ 16–25 FPS.
  CLAUDE.md 2.1 "tespitten uyarıya ≤2 sn" hedefinin çok altında. ✓
- Kalabalık bahçe (10+ kişi): kırpıntı sayısıyla doğrusal artar; bu yüzden weapon
  yalnızca `enabled_cameras` (giriş kamerası) üzerinde çalışır — tasarım gereği.

## weapon_m eğitim durumu ve hedefler

`runs/weapon/weapon_m` (yolo11m, 48 epoch) **val metrikleri**:

| Metrik | Değer | CLAUDE.md 2.1 hedefi | Durum |
|---|---:|---:|:--:|
| precision(B) | %92.1 | ≥ %90 | ✓ |
| recall(B) | %86.1 | ≥ %85 | ✓ |
| mAP50 | %91.0 | — | — |
| mAP50-95 | %67.8 | — | — |

Sınıflar: `handgun`, `long_gun`, `knife` (kod beklentisiyle birebir uyumlu).

**Önemli:** Bu sayılar genel val-seti metrikleridir. CLAUDE.md 2.1, modülün pilotta
açılması için ek olarak şunları şart koşar ve bunlar **henüz ölçülmedi**:
- Zor negatiflerle (telefon, şemsiye, sopa, oyuncak tabanca…) test — yanlış alarm
  ≤ 1/kamera-gün.
- Farklı ışık/mesafe/açı altında ayrı performans raporu.

Bu yüzden `configs/default.yaml` → `detectors.weapon.model_weights` **`null`**
(kapalı) kalmaya devam eder. Aşağıdaki config yalnızca kontrollü deneme içindir.

## Zor negatif değerlendirmesi (modülü açmadan önceki son kapı)

`scripts/evaluate_weapon_hard_negatives.py`, üretimdeki yolu birebir yansıtır
(poz → `extract_hand_crops` → weapon). Verilen klasördeki tüm görüntüler negatiftir;
modelin ürettiği her tespit yanlış alarmdır.

```
python scripts/evaluate_weapon_hard_negatives.py \
    --images data/hard_negatives --device cuda \
    --pose-weights yolo11n-pose.pt \
    --weapon-weights runs/weapon/weapon_m/weights/best.pt
```

Beklenen klasör yapısı (alt klasörler = kategori, rapora kırılım olarak girer):

```
data/hard_negatives/
    phone/      *.jpg   # telefon tutan kisiler
    umbrella/   *.jpg   # semsiye
    stick/      *.jpg   # sopa
    toy_gun/    *.jpg   # oyuncak/replika tabanca
```

Çıktı bir **conf-eşik taraması**dır: her eşikte kaç görüntünün yanlış alarm ürettiği.
Hedef, bu set üzerinde FP görüntü ~0 olacak eşiği bulup `detectors.weapon.conf`'a
yazmak; ardından `recall`'ın hâlâ ≥%85 kaldığını pozitif sette doğrulamak.

### İlk sonuç (13 benzersiz görsel)

Not: Set 37 dosya içeriyordu ama 6 görsel aynı anda birden çok kategori klasörüne
kopyalandığı için (her sahnede birden çok tür nesne var) yalnızca **13 benzersiz**
görsel var. Script içerik-hash'iyle tekilleştirir (`--no-dedupe` ile kapatılabilir);
aşağıdaki sayılar 13 benzersiz görsel üzerinedir (78 el kırpıntısı).

| conf | FP görüntü | FP oran | FP kırpıntı | baskın sınıf |
|---:|---:|---:|---:|---|
| 0.25 | 6 | %46.2 | 12 | handgun:5, knife:6 |
| 0.40 | 3 | %23.1 | 6 | handgun:4, knife:2 |
| 0.50 | 2 | %15.4 | 4 | handgun:4 |
| 0.60 | 1 | %7.7 | 1 | handgun:1 |
| **0.70** | **0** | **%0.0** | **0** | — |
| 0.80 | 0 | %0.0 | 0 | — |

**Kategori kırılımı @conf=0.50:** yanlış alarmların tamamı kalabalık/karışık
(`all_items`) sahnelerden (2/6). Tek nesneli basit zor negatifler
(phone/stick/toy_gun/umbrella) **0 yanlış alarm** veriyor.

**Yorum:**
- Varsayılan `conf=0.50`'de FP oranı %15.4; dağıtım için hâlâ yüksek. Model, baskın
  olarak **handgun** halüsine ediyor; bunlar kalabalık/uzak sahnelerde (eller minik)
  çıkıyor. Bu, weapon'ın neden yalnızca yakın giriş kamerasında çalışması gerektiğini
  (CLAUDE.md 2.1) doğruluyor.
- Bu küçük sette **conf=0.70** FP'yi sıfırlıyor.

### Recall–güven dengesi (val seti, eğitimdeki `BoxR_curve.png`)

Recall, eğitim sırasında val seti (`weapon_dataset_full_v2`) üzerinde her güven
eşiği için hesaplandı. Zor negatif FP oranıyla birlikte:

| conf | Recall (val, tüm sınıflar) | Zor negatif FP | Her iki hedef? |
|---:|---:|---:|:--:|
| 0.50 | ~%85 (≥%85 ✓) | %15.4 (✗) | hayır |
| 0.60 | ~%80 | %7.7 | hayır |
| 0.70 | ~%63 (✗) | %0 (✓) | hayır |
| 0.80 | ~%35 | %0 | hayır |

**Kesin sonuç: tek bir güven eşiği iki hedefi birden sağlayamıyor.**
- Recall ≥%85 için conf ≤~0.50 gerekir → zor negatif FP %15.4 (çok yüksek).
- Zor negatif FP ≈0 için conf ≥~0.70 gerekir → recall ~%63'e çöker.
- Ortak nokta yok. Üstelik bu recall temiz katalog val setinde; gerçek bahçe
  ortamında daha düşük olur.

**Kök neden** (`val_batch*_pred.jpg`): val/eğitim seti çoğunlukla temiz stüdyo/
katalog fotoğrafı (beyaz zeminde tüfek, ürün fotoğrafı). Dağıtım ortamını
(kalabalık/uzak CCTV) temsil etmiyor. Bu yüzden katalogda yüksek recall gerçek
sahneye taşınmıyor.

**Sonuç:** Kapı "ölçülmedi" değil, **doğrulanmış şekilde geçilemiyor**.
`detectors.weapon.model_weights` **`null`** (kapalı) kalır. Modülün açılabilmesi
için model yeniden eğitilmeli:
- Eğitim setine dağıtım-ortamı görselleri (uzak/kalabalık, giriş kamerası açısı).
- Eğitim setine zor negatifler (telefon/sopa/şemsiye/oyuncak) negatif örnek olarak.
- Sonra bu tablo yeniden üretilip recall≥%85 ∧ FP≈0 ortak eşiği aranmalı.

### Yeniden eğitim denemesi (fine-tune) — hâlâ geçemedi

weapon_m'den ince ayar yapıldı (`weapon_m_ft`, 42 epoch, Kaggle T4x2): gerçek CCTV
dağıtım-ortamı (5149 kare) + ~5600 zor negatif (Sohas benzer-nesneler + CCTV arka
plan + AI bahçe sahneleri) eklendi. **Sonuç olumsuz:**

| Ölçüm | weapon_m | weapon_m_ft (fine-tune) |
|---|---:|---:|
| Val precision / recall | %92 / %86 | %93 / %87 (nominal ↑) |
| Zor negatif FP @0.50 (aynı 64 görsel, el kırpıntısı) | %48 | **%53 (↑ kötü)** |
| Zor negatif FP @0.70 | %8 | **%19 (↑ kötü)** |
| Confusion matrix: gerçek background → handgun | — | **%78** |

Val metrikleri iyileşse de dağıtım yolu (el kırpıntısı) düzelmedi, hatta kötüleşti.
**Kök neden:** (1) eğitim seti hâlâ ~%92 silah görseli — 62k katalog pozitifi, ~5600
arka planı (%8) eziyor, "elde nesne = silah" önyargısı kırılamıyor; (2) zor negatifler
tam-kare eklendi ama FP, bileğe zoom yapılmış **kırpıntıda** oluşuyor (yanlış ölçek/domain).

**Gerçek çözüm (sonraki iterasyon):** katalogu ~10k'ya indir + **kırpıntı-seviyesi**
negatif ekle (pose ile sahnelerden el kırpıntılarını çıkarıp negatif kullan; eğitim
ile çıkarım aynı ölçekte olsun), veya giriş kamerasında tam-kare çıkarıma geç.
Bu tutturulana dek modül kapalı kalır.

> Görüntü toplama kuralı (CLAUDE.md 2.1): kapalı alanda, yetişkin gözetiminde,
> açıkça oyuncak/replika nesnelerle. Kamu alanında çekim yapılmaz.

## Ağırlıkları bağlama (kontrollü deneme config'i)

```yaml
model:
  device: cuda            # RTX 3050 -> GPU'ya git (artik tum dedektorlere aktariliyor)
detectors:
  weapon:
    model_weights: runs/weapon/weapon_m/weights/best.pt
    enabled_cameras: [giris_kapisi]   # yalnizca yakin mesafe giris kamerasi
  smoke_fire:
    model_weights: runs/smoke_fire/smoke_fire_m_v2/weights/best.pt
```

> `device` artık yalnızca poz dedektörüne değil, weapon/vehicle/unattended/
> smoke_fire dedektörlerine de aktarılıyor (`pipeline.py` build_* fonksiyonları).
