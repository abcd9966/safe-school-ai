# SAFE SCHOOL AI — Master Proje Açıklaması

> Bu dosya projenin kurallarını ve güncel durumunu anlatır. Kod yazmadan önce baştan sona oku.
> Bir **kapsam sınırı değildir**: mühendislik işleri "gelecek aşama" ya da "prototip" gerekçesiyle
> ertelenmez, gerekiyorsa önerilir ve yapılır. Yalnızca **Bölüm 3'teki değiştirilemez kurallar**
> ile çelişen bir şey gerekiyorsa önce sor.

## 1. Proje Özeti

SAFE SCHOOL AI, okul kameralarının görüntülerini gerçek zamanlı analiz ederek olağan dışı
güvenlik olaylarını erken tespit eden ve yetkili personeli bilgilendiren, **gizlilik odaklı**
bir erken uyarı sistemidir.

Sistem bir **karar destek aracıdır**, karar verici değildir. Ürettiği her uyarı bir
"olası olay" bildirimidir; kesin tespit değildir ve insan doğrulamasından geçer.

**Şu anki aşama:** Çoklu kameraya hazır, tamamen yerel çalışan sistem (CPU veya tek GPU,
tek süreçte kamera başına bir iş parçacığı, kameralar arası ortak model ve toplu çıkarım). Hedef: ürün kalitesinde, ölçülebilir ve
dayanıklı bir sistem ile saha pilotu. Saha pilotu izinleri (Bölüm 10) alınana kadar gerçek
öğrenci görüntüsü kullanılmaz.

## 2. Tespit Edilen Olaylar

Önem seviyeleri: `BILGI` < `UYARI` < `KRITIK`. Durum sütunu: kodun ve ölçümün nerede olduğu.

| Kod | Olay | Temel sinyal | Varsayılan önem | Durum |
|---|---|---|---|---|
| `INTRUSION` | Yasak bölgeye / mesai dışı giriş | Ayak noktası poligon içinde + saat çizelgesi | UYARI | Gerçek videoda %100/%100 (UR Fall demo) |
| `FALL` | Düşme | Gövde açısı, bbox en/boy oranı, kalça noktasının ani düşüşü | UYARI | Gerçek videoda %100/%100 (UR Fall demo) |
| `IMMOBILE` | Düştükten sonra yerde hareketsiz kalma | `FALL` sonrası N saniye düşük keypoint hareketi | KRİTİK | Sentetik testler |
| `FIGHT` | Kavga / itişme | Yakın 2+ kişi, yüksek bilek hızı, süreklilik + iskelet doğrulayıcısı | UYARI (uzarsa KRİTİK) | RWF-2000 val: R %71,0 / P %87,7 / yanlış alarm %10,0 (hedef R ≥ %75 değil) |
| `CROWD` | Ani kalabalık toplanması | Bölgede kısa sürede kişi sayısı eşik üstü; zil saatlerinde eşik yükselir | BİLGİ / UYARI | Sentetik testler |
| `WEAPON` | Silah / kesici alet | Bilek çevresi kırpıntısında özel dedektör (Bölüm 2.1) | KRİTİK | v4 (2026-12-26): 5 okul kamerasının eğitimde kullanılmamış 125 dk'lık görüntüsünde 0, lobi tezgâhında saatte 12 yanlış alarm; holdout recall 13/13 (iyimser); eski model saatte 142 (bkz. 2.1); **kapalı** |
| `VEHICLE` | Okul saatinde bahçeye araç girişi | COCO car/truck/motorcycle/bus + poligon + saat çizelgesi | UYARI | Kod + testler; gerçek video bekliyor |
| `CLIMB` | Duvar/çitten tırmanma | Çit hattı ince poligon; bilekler baş üstünde, ayak yükseliyor, süre eşiği | UYARI | Kod + testler; gerçek video bekliyor |
| `PANIC` | Ani dağılma / koşuşma | Ortalama hızda ani artış + yönlerin ortak noktadan dışa açılması; zil saatinde eşik yükselir | UYARI | Kod + testler; gerçek video bekliyor |
| `UNATTENDED` | Sahipsiz bırakılmış nesne | COCO backpack/handbag/suitcase T süre sabit, yarıçapta kimse yok; yalnızca seçili bölge ve okul saati dışı | BILGI | Kod + testler; gerçek video bekliyor |
| `SMOKE_FIRE` | Duman veya alev belirtisi | FASDD_CV ile eğitilmiş ayrı model + ≥2 sn süreklilik (`alerts.per_type`) | KRİTİK (insan doğrulamasıyla) | Görüntü düzeyi @0,40 R %97 / FP %0,5; zor negatif testi yok; **kapalı** |

"Kapalı" modüller config'te `model_weights: null` ile devre dışıdır; olay düzeyindeki
hedefleri gerçek videoda tutmadan açılmaz.

### Bilerek yapılmayanlar
- Yüz tanıma, biyometrik kimlik, kişi yeniden tanıma (re-ID), kıyafet/özellik eşleştirme
- Ses kaydı ve ses analizi
- Otomatik 112 araması veya herhangi bir otomatik dış bildirim
- Bireysel öğrenci davranış profili, puanlama ve geçmiş takibi
- **"Uzun süre yalnız kalan öğrenci" olayı:** kişinin sosyal davranışını izlemek demektir ve
  davranış profili yasağıyla çelişir. Güvenlik açısından önemli durum (yerde hareketsiz kalma)
  `IMMOBILE` ile karşılanır.

## 2.1 Silah Tespiti Modülü (`WEAPON`)

Silah ve kesici alet tespiti projenin öncelikli hedeflerinden biridir. Alarm yönetimi ve
değerlendirme altyapısı hazır olduğu için modül kodda tamamdır; açılması ölçüme bağlıdır.

### Neden zor
- **Nesne çok küçük.** Geniş açılı bir bahçe kamerasında tabanca veya bıçak 10–30 pikselde kalır.
  Tüm kareye bakan bir model bunu güvenilir şekilde göremez.
- **Karışan nesneler çok.** Telefon, şemsiye, sopa, oyuncak silah, cetvel, matara, uzaktan kumanda.
- **Yanlış alarmın bedeli yüksek.** Gereksiz panik yaratır ve personelin sisteme güvenini kaybettirir.
  Kaçırılan alarmın bedeli ise daha da yüksektir. Bu nedenle eşik ayarı dikkatle ölçülmelidir.

### Yaklaşım: iki aşamalı, ele odaklı tespit
1. YOLO-Pose kişiyi ve bilek keypoint'lerini zaten buluyor.
2. Her bileğin çevresinden, **tam çözünürlüklü kareden** kırpıntı alınır
   (bilek çevresi, kişi boyuna göre normalize: `crop_size_ratio`).
3. Bu kırpıntılarda silah/bıçak için eğitilmiş özel bir dedektör çalışır
   (`handgun`, `long_gun`, `knife` sınıfları).
4. Destekleyici sinyal (`detectors.weapon.posture`): kolun öne uzatılıp sabit tutulması mevcut
   bir tespitin skorunu artırabilir, **tek başına alarm üretmez**.
5. Zamansal doğrulama: aynı track'te art arda en az `k` karede tespit gerekir.

### Eğitim stratejisi: model eğitim domaini = çıkarım domaini (kritik ders)
Çıkarım iki aşamalı olduğu için (poz → `extract_hand_crops` → weapon dedektörü),
weapon modeli **yalnızca bileğin ~0.5×bbox karesine** bakar. Dolayısıyla model de
**el-kırpıntıları üzerinde** eğitilmelidir, tam-kare silah fotoğraflarıyla değil.

Bu ders deneyle öğrenildi: tam-kare katalog (ürün/stüdyo) fotoğraflarıyla eğitilen
model, el-kırpıntısı çıkarımında "elde nesne = silah" önyargısına düşüp zor
negatiflerde aşırı yanlış alarm üretti (held-out arka planın ~%78'i handgun; okul
bahçesi el-kırpıntısı yanlış alarmı @conf=0.50 ~%53). Model boyutunu büyütmek
(nano→m→ince-ayar) bunu **kötüleştirdi** — sorun kapasite değil, domaindi.

Çözüm boru hattı (`scripts/`):
- `mine_hand_crop_dataset.py`: aynı `pose → extract_hand_crops` yolunu gerçek
  görüntülere uygular, kırpıntıları YOLO seti olarak kaydeder. GT silah kutusu
  kırpıntıyla yeterince örtüşürse pozitif (koordinat kırpıntı-yerel remap edilir),
  aksi halde negatif. Katalog ürün fotoğrafları kendiliğinden elenir (kişi yok →
  bilek yok → kırpıntı yok). Negatif kaynakları (Sohas confuser'ları, okul bahçesi
  zor negatifleri, CCTV arka planı) bol tutulur; set ~%50 negatif olmalıdır
  (tam-kare eğitimde arka plan yalnızca ~%8'di — hatanın ana nedeni buydu).
- `split_handcrop_dataset.py`: **kaynak-kare bazlı** (ardışık video kareleri aynı
  split'te) sızıntısız train/val böler ve `data.yaml` üretir.
- `evaluate_weapon_crop_val.py`: held-out val kırpıntılarında (kontaminasyonsuz)
  conf-eşik taraması — negatif kırpıntı yanlış pozitif oranı × pozitif recall.

Ölçülen sonuç: kırpıntı-domaini ince-ayarı negatif-kırpıntı yanlış alarmını
@conf=0.50 **%53 → %5.0**'e düşürdü (yaklaşım doğrulandı). Tam Kaggle koşusu
(26 epoch, `runs/weapon_crop_full/best.pt`) held-out 10.345 kırpıntıda eşik
**0,36'da recall %86,0 / yanlış alarm %4,7** verdi: kırpıntı düzeyindeki hedef
sağlandı. **Uyarı:** bu bölme kaynak kare bazlıdır; aynı videonun (CCTV mock attack,
eğitim videoları) art arda kareleri train ve val'e dağılmıştır (CCTV'nin 15 bölümünün 15'i
iki tarafta da var). Bu sızıntı yüzünden kırpıntı sonucu iyimserdir; `cctv_guns` de artık
held-out test olarak kullanılamaz.

**Olay düzeyi yanlış alarm (2026-12-24, hedef tutmadı):**
`scripts/evaluate_weapon_negative_videos.py` ile, eğitimde hiç kullanılmamış RWF-2000
val NonFight (200 gerçek CCTV videosu, 16,4 dk) tam pipeline'dan geçirildi. Eşik 0,36'da
39 WEAPON alarmı (videoların %16'sı), **saatte 142 yanlış alarm**; hedef kamera başına
günde ≤ 1. Alarmların 38'i handgun; elle bakılan en yüksek skorlu örneklerde silah yok
(asansör düğmesi, raf, elde telefon/kâğıt). Skor ≥ 0,6 olanlar bile saatte ~15.
Olay düzeyi recall, eğitimde kullanılmamış silahlı video olmadığı için ölçülmedi.
Modül `detectors.weapon.model_weights: null` (kapalı) kalır.

**Yanlış alarmı azaltmak için yeniden eğitim (2026-12-25/26, v2 → v4):**
- *Neden:* eğitim kırpıntıları 88–362 px iken RWF yanlış alarm kırpıntıları 20–256 px
  (ortanca ~52) idi: model küçük, bulanık el görüntülerini büyütülmüş hâlde hiç görmemişti.
- *Veri:* silahsız videolardan zor negatif madenciliği (`scripts/mine_video_hard_negatives.py`:
  RWF train NonFight + MEVA okul kameraları, CC BY 4.0); kırpıntıların düşük çözünürlüklü
  kopyaları; **video bazlı** sızıntısız bölme (`split_handcrop_dataset.py`, 6 mock-attack
  segmenti holdout: `configs/weapon_holdout_segments.txt`). RWF Fight'tan gelen zor
  kırpıntılar çıkarıldı (bazı kavga/soygun kliplerinde gerçek silah var). v4'e ayrıca MEVA
  lobi kamerasının 20 klibinden (test kliplerinden farklı günler) 3.160 kırpıntı eklendi.
- *Kapı:* `detectors.weapon.min_crop_px: 64`. Silahlı olay kırpıntıları ≥ 82 px idi,
  yanlış alarmların yarısı 20–56 px kırpıntılardan geliyordu.
- *Eğitim:* `scripts/train_weapon_crops.py`, imgsz 320 ince ayar, 5'er epoch
  (`runs/weapon_crop_v2_e5_best.pt` → `v3_best.pt` → `v4_e5.pt`). Eşik 0,6, k-of-n 3/5.

Sonuçlar (eşik 0,6; holdout recall = eğitimle aynı site/kameralardan 6 mock-attack
segmenti, **iyimser**):

| Test | Eski (`weapon_crop_full`) | v2 | v3 | v4 |
|---|---|---|---|---|
| Holdout silahlı olay recall | ölçülmedi | 13/13 | 13/13 | 13/13 (ortanca gecikme 1,45 sn) |
| RWF train dev (160 video, 13,1 dk) | 19 alarm @0,36 | 0 | 0 | 2 (biri polis belindeki kılıf bölgesi) |
| RWF val NonFight (200 video, 16,4 dk) | 142/saat @0,36 | 11/saat | – | 11/saat (aynı 3 alarm: otobüs tutamağı, telefon, omuzda kutu) |
| MEVA test1 (5 kamera, 25 klip, 113,8 dk) | – | 12 alarm | – | – |
| MEVA test2 (aynı 5 kamera, başka günler, 25 klip, 125 dk) | – | 7 (yalnız G300+G421, 10 klip) | 6 | **0** |
| MEVA lobi testi (12 klip, 60 dk, ayrı günler) | – | – | 37 | 12 |

Lobi testindeki yanlış alarmların neredeyse hepsi kahve/atıştırmalık tezgâhında
(kasiyerin elleri, kart okuyucu, cüzdan); kırpıntılar 122–360 px olduğu için `min_crop_px`
işe yaramaz. Okul kantini kamerasında aynı sorun beklenir. Hedef (≤ 1 / kamera-gün)
tutmadığı için modül **kapalı kalır**. RWF val v2'de, test2 v3'te bir kez kullanıldı; v4
sonuçları bu setlere ikinci bakıştır (v4 bu setlere göre ayarlanmadı; v4'ün eşiği ve
verisi dev seti ve lobi madencilik klipleriyle belirlendi). 2 saatlik video ≤ 1/kamera-gün'ü kanıtlamaya yetmez; en az 3 kamera-günlük
gerçek okul kaydı (izinlerden sonra) gerekir.

### Kamera konumu
Bahçe kamerası tek başına yetersiz kalabilir. Silah tespiti için en verimli yer, kişilerin kameraya
yakın geçtiği **giriş kapıları ve turnikelerdir**. Modül kamera bazında açılıp kapatılır
(`detectors.weapon.enabled_cameras`).

**Kapsam (kullanıcı kararı, 2026-12-26):** WEAPON yalnızca giriş kameralarında açılacak; lobi,
kantin, sınıf kameralarında açılmaz. Olay düzeyi hedefler bu yüzden **giriş kamerası kaydında**
ölçülür. Lobi tezgâhı sonucu (v4: saatte 12) hedef dışı ortam olarak ayrıca raporlanır, gizlenmez.
Uyarı: giriş kamerası da elde telefon, kart, şemsiye, çanta taşıyan ve kameraya yakın geçen
insanlar görür; lobi tezgâhındaki sorun buraya da taşınabilir. Elimizde gerçek okul girişi kaydı
yok: hem zor negatif hem replika ile recall testi için giriş kamerası çekimi gerekir.

### Alarm kuralları
- Önem her zaman `KRITIK`'tir ve uyarı **anında** yetkili güvenlik personeline gider.
- Uyarı, operatörün birkaç saniyede karar verebilmesi için kırpılmış el bölgesi görüntüsünü,
  tam kareyi ve güven skorunu gösterir.
- 112 yine **otomatik aranmaz**. Operatör `DOGRULANDI` dediğinde acil durum kontrol listesi
  (112, kilitlenme/lockdown prosedürü, okul müdürü) ekranda açılır.
- `YANLIS_ALARM` olarak işaretlenen silah uyarılarının görüntüsü, kullanıcı onayıyla
  "zor negatif" örnek olarak eğitim setine eklenebilir.

### Veri
- Açık veri setleri: Granada Üniversitesi tabanca veri seti (Olmos ve ark.), kesici alet ve
  küçük nesne veri setleri (ör. Sohas) ve uygun lisanslı Roboflow setleri.
  **Her birinin lisansı kullanmadan önce kontrol edilir.**
- Kendi çekimler: kapalı alanda, yetişkin gözetiminde, okul yönetiminin bilgisi dahilinde,
  açıkça oyuncak veya replika nesnelerle yapılır. Kamu alanında bu tür çekim yapılmaz.
- **Zor negatifler zorunlu:** telefon, şemsiye, sopa, matara, kalem kutusu, oyuncak tabancayı
  elinde tutan kişiler. Model bunlarla da test edilmeden sahaya çıkmaz.

### Hedefler (olay düzeyi)
| Metrik | Hedef |
|---|---|
| Recall (giriş kamerası, yakın mesafe) | ≥ %85 |
| Precision | ≥ %90 |
| Yanlış alarm | ≤ 1 / kamera-gün |
| Tespitten uyarıya gecikme | ≤ 2 sn |

Bu hedefler tutturulmadan modül pilot uygulamada etkinleştirilmez.

### Etik
- Tespit yalnızca **nesneye** dayanır. Kişinin görünüşü, kıyafeti veya yaşı hiçbir şekilde skora katılmaz.
- Değerlendirme raporu, farklı ışık koşullarında, mesafelerde ve kamera açılarında performansı
  ayrı ayrı gösterir. Böylece modelin zayıf olduğu durumlar gizlenmez.

## 3. Değiştirilemez Kurallar (Gizlilik ve Etik)

Bu kurallar kodda zorunlu olarak uygulanır ve testlerle korunur. Bunlarla çelişen bir
değişiklik gerekiyorsa önce sor.

1. **Kimliksizlik.** Hiçbir tabloda yüz, kimlik, öğrenci adı veya kalıcı kişi tanımlayıcısı
   bulunmaz. Track ID'ler oturum içi geçici ID'lerdir; diske kimlik olarak yazılmaz.
2. **Saklama süresi.** Olay görselleri olay meta verisi (zaman, tür, skor, durum) ile birlikte
   saklanır. `retention.days` tanımlıysa süresi dolan görseller otomatik silinir; kayıtlar silinmez.
   Snapshot'lar bulanıklaştırılmaz (kullanıcı kararı, 2026-12-20).
3. **Erişim kaydı.** Olay görüntüleme, durum değiştirme ve dışa aktarma işlemleri ile sistemin
   kendi yaptığı değişiklikler (zaman aşımı, saklama temizliği) `audit_log` tablosuna yazılır
   (kim, ne zaman, ne yaptı).
4. **İnsan doğrulaması.** Sistem hiçbir olayı kendi başına "doğrulandı" durumuna getiremez.
   112 / acil durum prosedürü yalnızca operatör olayı `DOGRULANDI` yaptıktan sonra
   arayüzde **bir kontrol listesi olarak** gösterilir; sistem arama yapmaz.
5. **Dil.** Arayüz ve uyarı metinlerinde "suç", "saldırgan", "şüpheli kişi" gibi
   suçlayıcı ifadeler kullanılmaz. Örnek: "Olası düşme tespit edildi — kontrol ediniz".
6. **Yerel çalışma.** Dış servis çağrısı yok; sistem tamamen yerel ve internetsiz çalışabilir
   (model ağırlıkları önceden indirildikten sonra).

## 4. Mimari

Tek süreçli modüler monolit; kamera başına bir iş parçacığı. Pipeline ve API ayrı süreçlerdir,
veritabanı (SQLite/WAL varsayılan, PostgreSQL seçeneği) üzerinden haberleşir.

```
[MultiCameraSupervisor]  kamera başına thread, çöken/donan kamerayı yeniden kurar (bekçi)
   │
   ├─ [ModelRegistry]  ortak model örnekleri; poz/COCO için kameralar arası toplu çıkarım
   ├─ [VideoSource]   webcam/dosya/RTSP; analiz saati + duvar saati + monotonik + PTS
   ├─ [PoseTracker]   ortak YOLO-Pose + kamera başına ayrı ByteTrack
   ├─ [TrackBuffer]   track başına zaman penceresi, One-Euro keypoint yumuşatma
   ├─ [LoadGovernor]  yük altında yalnızca VEHICLE/UNATTENDED/CROWD seyrekleşir
   ├─ [CandidateOrchestrator]  tüm dedektörler tek arayüzde (FrameContext → EventCandidate)
   │     ├─ track tabanlı: FALL/IMMOBILE, FIGHT, INTRUSION, CROWD, CLIMB, PANIC
   │     └─ görüntü tabanlı (interval_s ile seyrek): WEAPON, VEHICLE, UNATTENDED, SMOKE_FIRE
   ├─ [AlertManager]  k-of-n doğrulama (türe özel), cooldown, önem, durum makinesi
   └─ [AsyncEventWriter]  snapshot + olay kaydı + outbox (aynı transaction), checkpoint
            │
            ▼
        [SQLite/WAL | PostgreSQL]  Alembic sürümlü şema
            │
            ▼
[FastAPI]  REST + /ws/alerts (outbox) + /health/ready + /runtime + /metrics + bakım görevi
            │                                  istek sınırı, API anahtarı döndürme
            ▼
[Operatör konsolu /console/]  API ile gelen statik arayüz: canlı kameralar, uyarı kuyruğu,
            ▲                 olay inceleme, raporlar, sistem   (+ Streamlit: bölge/teneffüs ayarı)
[Caddy]  yerel TLS (tls internal), güvenlik başlıkları; / → konsol, /api/* → API,
         /stream/* → MJPEG, /panel/* → Streamlit
```

### Modüllerin sorumlulukları
- **supervisor:** Config'teki tüm kaynakları tek süreçte çalıştırır (`run_pipeline.py --db X
  --all-sources`). Bir kameranın hatası diğerlerini durdurmaz; `supervisor.restart_delays_s`
  aralıklarıyla yeniden kurulur. Dosya kaynağı bitince kamera "finished" olur. Bekçi thread'i
  `stale_frame_after_s` boyunca kare ilerlemeyen kamerayı durdurup yeniden kurar.
- **ingest:** Ayrı thread'de kare okur, FPS sınırlar, canlı kaynakta yeniden bağlanır.
  Canlı kaynakta analiz saati duvar saatine sabitlenmiş monotonik saattir (saat geri alınsa da
  süreler bozulmaz) ve tüketici geride kalırsa en yeni kare tutulur. Dosya kaynağında zaman
  videonun PTS'idir, `max_fps` video zamanına göre örnekler, kare atlanmaz;
  `realtime=False` beklemeden deterministik tekrar oynatma sağlar.
- **vision:** YOLO-Pose (`yolo11n-pose` varsayılan) ile kişi bbox'ı ve 17 COCO keypoint'i.
  `vision/inference.py`: `YoloPredictor` (tek model, kilitli), `BatchingPredictor` (kameralardan
  gelen kareleri `inference.max_batch`/`max_wait_ms` ile toplar), `ModelRegistry` (aynı ağırlık
  bir kez yüklenir). ByteTrack model nesnesinden ayrıdır: her `PoseTracker` kendi
  `BYTETracker`'ını tutar, ID'ler kameralar arasında karışmaz (`model.track` ile birebir aynı
  sonuç doğrulandı). Ortak COCO modeli VEHICLE ve UNATTENDED arasında paylaşılır. FP16
  (Ultralytics 8.4+ `quantize=16`, eskilerde `half`) ve `.onnx`/`.engine` desteklenir.
- **analysis:** `TrackBuffer` ve dedektörler. Track tabanlı dedektörler yalnızca keypoint/bbox
  dizileri üzerinde çalışır, piksele erişmez; bu sayede sentetik verilerle test edilir.
  `analysis/runtime.py`: `FrameContext`, `CandidateProducer`, `ScheduledProducer`
  (pahalı modeller `detectors.<x>.interval_s` aralığıyla çalışır, ara karelerde son sonuç
  kullanılır), `LoadGovernor` + `SheddableProducer` (yük politikası, aşağıda). Yeni olay türü
  `CandidateProducer` olarak eklenir; pipeline'a `if` bloğu eklenmez.
- **yük politikası:** Kare işleme süresinin EMA'sı kare bütçesini (1000 / `max_fps`) aşarsa
  (histerezisli) yalnızca `load_shedding.sheddable` (VEHICLE, UNATTENDED, CROWD) modülleri
  `slowdown_factor` karede bir çalışır. FALL, IMMOBILE, FIGHT, WEAPON, SMOKE_FIRE korunur ve
  config doğrulaması bunların listeye eklenmesini reddeder. Tekrar oynatmada (`realtime=False`)
  kapalıdır. Durum `runtime_status.load_shedding_active` ile panele ve `/health/ready`'ye gider.
- **alerts:** Zamansal doğrulama (son `n` pencerenin en az `k`'sı, `alerts.per_type` ile türe
  özel ve `min_duration_s`), `alerts.merge_per_camera` (FIGHT/CROWD/PANIC/FALL/IMMOBILE: aynı kamera+bölgede
  eş zamanlı adaylar tek olay; ilk uyarı anı değişmez), cooldown, önem artışı, olay yaşam döngüsü (`last_seen_at`,
  `ended_at`) ve durum makinesi. Yeniden başlatmada açık olayların cooldown'u DB'den geri yüklenir.
- **storage:** SQLAlchemy; SQLite (WAL, busy timeout) varsayılan, `storage.db_url` ile
  PostgreSQL. **Repository katmanı dışındaki kod doğrudan SQL yazmaz.** Şema Alembic ile
  sürümlüdür (`storage/migrations/`, açılışta `upgrade head`; Alembic öncesi DB'ler de
  yükseltilir; ORM ↔ migrasyon farkı testle korunur; elle: `scripts/db_migrate.py`). Olay yazımı ayrı thread'de; güncellemeler
  `storage.event_update_interval_s` aralığıyla checkpoint'lenir, önem artışı ve bitiş hemen
  yazılır. Olay kaydı ile outbox kaydı aynı transaction'dadır. Snapshot yazılamazsa olay
  yine kaydedilir (`snapshot_path` boş).
- **privacy:** Saklama süresi temizliği ve audit log yardımcıları.
- **api:** FastAPI, API anahtarı ile yetkilendirme (`operator` | `admin`).
  - `GET /events`, `GET /events/{id}`, `PATCH /events/{id}/status`, `GET /events/{id}/snapshot`
  - `GET/POST /users` (yalnızca admin)
  - `WS /ws/alerts`: outbox'u bağlantı başına imleçle okur; `?after=<outbox_id>` ile kaldığı
    yerden devam; varsayılan olarak henüz kimseye ulaşmamış en eski bildirimden başlar.
    Mesaj = `EventOut` + `message_type` (`event.created` / `event.updated` /
    `event.status_changed`) + `outbox_id`.
  - `GET /users/me`, `GET /system` (kaynaklar, modül durumları, uyarı kuralları),
    `GET /events/{id}/audit` (olayın işlem geçmişi): operatör konsolu için.
  - `/console/`: operatör konsolu (`api/console/`, vanilla JS/CSS, derleme ve CDN yok);
    `/` buraya yönlenir. Anahtar yalnızca sekmenin `sessionStorage`'ında tutulur.
  - `GET /health` (canlılık), `GET /health/ready` (DB, kamera güncelliği, yazım hatası,
    iletilmemiş bildirim, yük politikası; yetki istemez), `GET /runtime` (kamera metrikleri).
  - `GET /metrics`: Prometheus metin formatı (kamera sayaçları, olay sayıları, bekleyen outbox,
    olay → bildirim iletim gecikmesi özeti). Varsayılan olarak API anahtarı ister.
  - `POST /users/me/rotate-key`, `POST /users/{ad}/rotate-key` (admin): API anahtarı
    döndürme; eski anahtar hemen geçersizleşir, audit'e yazılır.
  - İstek sınırı: istemci başına token bucket (`api.rate_limit_*`), aşımda 429 + `Retry-After`.
  - Arka plan bakım görevi: süresi dolan `YENI` olayları `ZAMAN_ASIMI` yapar, saklama temizliği.
- **dashboard:** Streamlit; artık asıl operatör arayüzü `api/console/`'dur, Streamlit
  bölge/teneffüs ayarları için kullanılır. Çoklu kamera görünümü (`/runtime` + kamera başına MJPEG
  `/stream/<kamera>`), outbox WebSocket'inden canlı uyarılar (`dashboard/live_ops.py`,
  koparsa `?after=` ile kaldığı yerden), olay listesi, doğrulama butonları, metrikler, sistem
  sayfası (`/health/ready`, kamera durumları, yük politikası, olay → panel gecikmesi), bölge ve
  teneffüs ayarları (`configs/overrides.yaml`, pipeline sıcak yeniler).
- **replay:** `safeschool/replay.py` + `scripts/record_replay.py`: bir videonun poz/takip çıktısı
  anonim iskelet akışı olarak `data/replay/` altına kaydedilir; regresyon testi bunu gerçek
  `Pipeline`'dan geçirip altın olay listesiyle karşılaştırır. Bilinçli dedektör/config
  değişikliğinden sonra `record_replay.py --regolden` çalıştırılır ve fark gözden geçirilir.
- **deploy:** `docker-compose.yml` (api, dashboard, Caddy TLS; pipeline profili),
  `docker-compose.postgres.yml`, `deploy/Caddyfile`, `scripts/e2e_docker.sh`.
- **evaluation:** Etiketli videolara karşı olay bazında precision/recall, saatlik yanlış alarm
  ve gecikme.

### Olay durum makinesi
```
YENI → INCELENIYOR → DOGRULANDI
                   → YANLIS_ALARM
YENI → ZAMAN_ASIMI   (config'deki süre içinde kimse bakmazsa; kayıt silinmez)
```

## 5. Teknoloji Yığını

- Python 3.11+
- `ultralytics` (YOLO-Pose + yerleşik ByteTrack), `torch`, `opencv-python`
- `numpy`, `pydantic` v2, `pyyaml`
- `fastapi`, `uvicorn`, `websockets`
- `streamlit`
- `sqlalchemy` + `alembic`; SQLite (varsayılan) veya PostgreSQL (`psycopg`, `postgres` extra)
- `pytest`, `ruff`
- Paket yönetimi: `pyproject.toml`; Docker / docker-compose, Caddy (yerel TLS)

> Not: Ultralytics AGPL-3.0 lisanslıdır. Ticari veya kapalı kaynak dağıtıma geçmeden önce
> lisans yeniden değerlendirilmelidir. README'de belirtilmiştir.

## 6. Dizin Yapısı

```
SI School Security/
├── CLAUDE.md, README.md, pyproject.toml, Dockerfile, docker-compose*.yml
├── deploy/Caddyfile           # yerel TLS reverse proxy
├── configs/
│   ├── default.yaml           # kaynaklar, bölgeler, eşikler, saat çizelgesi, saklama, supervisor
│   ├── demo.yaml              # UR Fall demo bölgesi
│   └── overrides.yaml         # panelin yazdığı sıcak ayarlar (opsiyonel)
├── src/safeschool/
│   ├── config.py, config_watcher.py, logging_setup.py, __main__.py
│   ├── pipeline.py            # tek kameralı orkestratör + build_* fabrikaları
│   ├── supervisor.py          # çoklu kamera denetleyicisi
│   ├── maintenance.py         # zaman aşımı + saklama bakımı
│   ├── replay.py              # kayıtlı iskelet akışıyla regresyon tekrar oynatması
│   ├── ingest/video_source.py
│   ├── vision/                # inference (registry/batching), pose_detector, tracker,
│   │                          # object_detector, weapon_detector, smoke_fire_detector, hand_crops
│   ├── analysis/              # track_buffer, geometry, smoothing, runtime,
│   │   │                      # pose_fight_classifier, fight_volume, weapon_posture
│   │   └── detectors/         # base, intrusion, fall, fight, fight_volume, crowd, weapon,
│   │                          # vehicle, climb, panic, unattended, smoke_fire
│   ├── alerts/                # models, manager
│   ├── privacy/retention.py
│   ├── storage/               # db, repository, event_writer, migrations/ (Alembic)
│   └── api/                   # main, auth, schemas, mjpeg_stream, rate_limit, routes/,
│                              # console/ (operatör konsolu: index.html, console.js/.css)
├── dashboard/                 # app.py, live_ops.py (WebSocket/metrics yardımcıları), theme.css
├── scripts/                   # run_pipeline, evaluate*, train_*, mine/split veri, benchmark,
│                              # db_migrate, record_replay, e2e_docker.sh
├── tests/unit/, tests/integration/   # integration: gerçek uvicorn + WebSocket + panel
├── runs/                      # eğitilmiş ağırlıklar (git'e girmez)
└── data/                      # git'e girmez: raw/, samples/, labels/, db/, events/, replay/
```

## 7. Veri Modeli (SQLite / PostgreSQL, Alembic sürümlü)

- `events`: id, event_key (kalıcı anahtar), camera_id, event_type, severity, status, score,
  started_at, last_seen_at, ended_at, created_at, updated_at, zone_name, track_ids (JSON),
  snapshot_path, details (JSON: tetikleyen ölçümler), model_version, config_hash,
  zone_version, pipeline_run_id
- `event_outbox`: id, event_id, message_type, created_at, published_at
- `runtime_status`: camera_id, pipeline_run_id, last_frame_at, frames_processed,
  dropped_frames, last_inference_ms, last_frame_latency_ms, event_queue_depth,
  event_write_failures, load_shedding_active, processing_ms, updated_at
- `audit_log`: id, user, action, event_id (nullable), timestamp, meta (JSON)
- `users`: id, username, role (`operator` | `admin`), api_key_hash, api_key_rotated_at

Hiçbir tabloda yüz, kimlik, öğrenci adı veya kalıcı kişi tanımlayıcısı bulunmaz.

## 8. Konfigürasyon

Tüm eşikler, süreler, bölgeler ve saat çizelgeleri `configs/default.yaml` dosyasındadır.
**Koda sabit sayı (magic number) gömülmez.** Bölümler:

- `sources`: id, uri (webcam index / dosya / rtsp://), max_fps
- `model`: pose ağırlığı, conf, device, half (FP16), keypoint yumuşatma
- `zones`: normalize poligonlar, kamera, aktif saatler
- `schedule`: okul saatleri, teneffüs aralıkları (`break_times`)
- `detectors.<tür>`: türe özel eşikler; görüntü modellerinde `model_weights`, `conf`, `interval_s`
- `alerts`: `confirm_k`, `confirm_n`, `cooldown_s`, `timeout_min`, `per_type`
- `privacy`, `retention.days`
- `maintenance`: bakım ve overrides yoklama aralığı
- `storage`: yazım kuyruğu, checkpoint aralığı, runtime raporu, bayat kamera eşiği, outbox
  yoklama, `db_url` (null = SQLite dosyası)
- `supervisor`: `restart_delays_s`, `max_restarts`, bekçi (`stale_frame_after_s`,
  `watchdog_interval_s`)
- `inference`: `max_batch` (`auto` = kamera sayısı), `max_wait_ms`
- `load_shedding`: `enabled`, `sheddable`, `slowdown_factor`, histerezis eşikleri
- `api`: `rate_limit_per_minute`, `rate_limit_burst`, `metrics_require_auth`

Mesafe ve hız eşikleri **piksel değil, kişinin bbox yüksekliğine göre normalize** edilir.
Böylece kameraya uzak ve yakın kişiler için aynı eşik çalışır.

## 9. Başarı Kriterleri

| Metrik | Hedef | Ölçülen |
|---|---|---|
| FALL recall / precision | ≥ %85 / ≥ %80 | %100 / %100 (UR Fall demo, tek video) |
| FIGHT recall / precision | ≥ %75 / ≥ %70 | %71,0 / %87,7 (RWF-2000 val; yanlış alarm %10,0) |
| INTRUSION recall | ≥ %95 | %100 (demo) |
| Yanlış alarm (UYARI ve üstü) | ≤ 1 / kamera-saat | Gerçek uzun kayıtta ölçülmedi |
| Olay başlangıcından uyarıya gecikme | ≤ 5 sn | FALL 3,55 sn, INTRUSION 3,83 sn |
| İşlem hızı (dizüstü CPU, nano model) | ≥ 10 FPS | CPU 12,1 / GPU 49,8 / 4 model 12,5 FPS |

`scripts/evaluate.py` her çalıştırmada bu tabloyu üretir. Gerçek kayıtta ölçülmemiş bir
sonucu "sağlandı" diye raporlama.

## 10. Veri Politikası

- Saha pilotu izinleri (KVKK aydınlatma metni, veli onamı, MEB/okul izni) alınana kadar
  gerçek öğrenci görüntüsü **kullanılmaz**.
- Kullanılacak kaynaklar: izinli gönüllü/aktör çekimleri, lisansı uygun açık veri setleri
  (düşme: UR Fall, Le2i; şiddet: RWF-2000; duman/alev: FASDD; silah: Bölüm 2.1; lisanslar
  kullanmadan önce kontrol edilir) ve `make_synthetic.py` ile üretilen sentetik keypoint dizileri.
- `data/` ve `runs/` klasörleri git'e girmez.

## 11. Kodlama Kuralları

- Kod, değişken ve fonksiyon adları İngilizce; arayüz metinleri ve uyarılar Türkçe.
  Yorum ve docstring Türkçe veya İngilizce olabilir, ancak dosya içinde tutarlı olmalı.
- Tip ipuçları zorunlu; `ruff` temiz olmalı.
- Her dedektörün sentetik veriyle hem pozitif hem negatif birim testi olmalı.
- Gizlilik kuralları (Bölüm 3) için ayrı testler olmalı.
- Gerçek eğitim koşuları kullanıcının onayıyla başlatılır.

## 12. Yol Haritası

### Tamamlananlar
- Bölüm 2'deki 11 olay türünün tamamı kodda ve testli
- Olay yaşam döngüsü, kaynak bilgisi (model/config/bölge/oturum), transactional outbox,
  outbox tabanlı canlı uyarılar
- Ortak dedektör arayüzü ve model çalışma sıklığı (`interval_s`)
- Kare zamanının ayrıştırılması (monotonik / duvar / PTS), deterministik tekrar oynatma
- Sağlık ve hazırlık uç noktaları, kamera bazlı çalışma metrikleri
- Çoklu kamera denetleyicisi (tek süreç, kamera başına thread, otomatik yeniden başlatma)
- Kameralar arası ortak model ve toplu çıkarım; ByteTrack model nesnesinden ayrıldı
- Yük altında öncelik politikası (kullanıcı kararı 2026-12-22: FALL/IMMOBILE/FIGHT/WEAPON/
  SMOKE_FIRE korunur, VEHICLE/UNATTENDED/CROWD seyrekleşir)
- Alembic sürümlü şema, `storage.db_url` ile PostgreSQL seçeneği
- `/metrics` (Prometheus), bayat kamera bekçisi, olay → bildirim iletim gecikmesi ölçümü
- Replay regresyon testleri (`data/replay/`: UR Fall demo, RWF kavga/normal, yaya videosu)
- Panel: `/health/ready`, `/runtime`, `/metrics`, outbox WebSocket; çoklu kamera görünümü
- Operatör konsolu (`/console/`, 2026-12-24): Streamlit yerine asıl operatör arayüzü;
  kamera başına tek uyarı birleştirmesi (`alerts.merge_per_camera`); CROWD'da biten
  track'lerin sayılması düzeltildi (`detectors.crowd.max_observation_gap_s`)
- Ultralytics `quantize` geçişi (eski sürümlerde `half`'a geri düşer)
- Caddy ile yerel TLS, istek sınırlama, API anahtarı döndürme; Docker uçtan uca betiği
  (`scripts/e2e_docker.sh`) ve Docker'sız uçtan uca testi (`tests/integration/`)

### Sıradaki mühendislik işleri
- Docker uçtan uca betiğini Docker kurulu bir makinede çalıştırmak (geliştirme makinesinde
  Docker yok; betik yazıldı, çalıştırılmadı)
- Çoklu kamerada toplu çıkarımın gerçek RTSP kameralarla verim ölçümü

### Veri veya eğitim bekleyenler
- FIGHT recall %71 → %75. 2026-12-22 eğitimi (kural adaylarında doğrulayıcı v2) yanlış
  alarmı %14,5 → %10,0'a indirdi ama recall'u artırmadı. Sınır kuralın kendisi: kural
  adayı RWF train kavga videolarının yalnızca %73,5'inde, val'de %82,5'inde oluşuyor ve
  doğrulayıcı alarm yalnızca kaldırabilir. Recall için poz kapsamı (iki kişinin birlikte
  görülmesi) ve aday üretimi iyileşmeli; okul ortamı verisi gerekir
  (2026-12-24: kural adaylarının bir kısmı aynı anda görülmeyen gözlemlerin eşleşmesinden
  geliyor; iki kişiyi aynı karede şart koşmak R'yi %50'ye, yalnızca ömrü kesişmeyen
  track'leri dışlamak (`fight.require_overlapping_tracks`) %70,0'a düşürdü, yanlış alarmı
  değiştirmedi; varsayılan kapalı)
- WEAPON olay düzeyinde gerçek video testi (giriş kamerası); v4 lobi/kantin tezgâhında
  saatte 12 yanlış alarm veriyor. Seçenekler: kamera bazlı yok sayma bölgesi, kendi
  çekimlerimizden zor negatif, ≥ 3 kamera-günlük test kaydı
- SMOKE_FIRE zor negatif testi (buhar, toz, gün batımı, kırmızı nesneler)
- CROWD, CLIMB, PANIC, VEHICLE, UNATTENDED için gerçek video değerlendirmesi
- Saha pilotu (KVKK aydınlatma metni, veli onamı, MEB/okul izni)
