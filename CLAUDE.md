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
tek süreçte kamera başına bir iş parçacığı). Hedef: ürün kalitesinde, ölçülebilir ve
dayanıklı bir sistem ile saha pilotu. Saha pilotu izinleri (Bölüm 10) alınana kadar gerçek
öğrenci görüntüsü kullanılmaz.

## 2. Tespit Edilen Olaylar

Önem seviyeleri: `BILGI` < `UYARI` < `KRITIK`. Durum sütunu: kodun ve ölçümün nerede olduğu.

| Kod | Olay | Temel sinyal | Varsayılan önem | Durum |
|---|---|---|---|---|
| `INTRUSION` | Yasak bölgeye / mesai dışı giriş | Ayak noktası poligon içinde + saat çizelgesi | UYARI | Gerçek videoda %100/%100 (UR Fall demo) |
| `FALL` | Düşme | Gövde açısı, bbox en/boy oranı, kalça noktasının ani düşüşü | UYARI | Gerçek videoda %100/%100 (UR Fall demo) |
| `IMMOBILE` | Düştükten sonra yerde hareketsiz kalma | `FALL` sonrası N saniye düşük keypoint hareketi | KRİTİK | Sentetik testler |
| `FIGHT` | Kavga / itişme | Yakın 2+ kişi, yüksek bilek hızı, süreklilik + iskelet doğrulayıcısı | UYARI (uzarsa KRİTİK) | RWF-2000 val: R %72,0 / P %83,2 (hedef R ≥ %75 değil) |
| `CROWD` | Ani kalabalık toplanması | Bölgede kısa sürede kişi sayısı eşik üstü; zil saatlerinde eşik yükselir | BİLGİ / UYARI | Sentetik testler |
| `WEAPON` | Silah / kesici alet | Bilek çevresi kırpıntısında özel dedektör (Bölüm 2.1) | KRİTİK | Kırpıntı düzeyi R %86,0 / FP %4,7; **kapalı** |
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
sağlandı. Olay düzeyindeki hedefler (aşağıdaki tablo) gerçek videoda
ölçülene kadar modül `detectors.weapon.model_weights: null` (kapalı) kalır.

### Kamera konumu
Bahçe kamerası tek başına yetersiz kalabilir. Silah tespiti için en verimli yer, kişilerin kameraya
yakın geçtiği **giriş kapıları ve turnikelerdir**. Modül kamera bazında açılıp kapatılır
(`detectors.weapon.enabled_cameras`).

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
SQLite (WAL) üzerinden haberleşir.

```
[MultiCameraSupervisor]  kamera başına thread, çöken kamerayı yeniden kurar
   │
   ├─ [VideoSource]   webcam/dosya/RTSP; analiz saati + duvar saati + monotonik + PTS
   ├─ [PoseTracker]   YOLO-Pose + ByteTrack (kamera başına ayrı takip durumu)
   ├─ [TrackBuffer]   track başına zaman penceresi, One-Euro keypoint yumuşatma
   ├─ [CandidateOrchestrator]  tüm dedektörler tek arayüzde (FrameContext → EventCandidate)
   │     ├─ track tabanlı: FALL/IMMOBILE, FIGHT, INTRUSION, CROWD, CLIMB, PANIC
   │     └─ görüntü tabanlı (interval_s ile seyrek): WEAPON, VEHICLE, UNATTENDED, SMOKE_FIRE
   ├─ [AlertManager]  k-of-n doğrulama (türe özel), cooldown, önem, durum makinesi
   └─ [AsyncEventWriter]  snapshot + olay kaydı + outbox (aynı transaction), checkpoint
            │
            ▼
        [SQLite/WAL]  events, event_outbox, runtime_status, audit_log, users
            │
            ▼
[FastAPI]  REST + /ws/alerts (outbox okur) + /health/ready + /runtime + bakım görevi
            │
            ▼
[Streamlit Paneli]  canlı görüntü, olay listesi, doğrulama, metrikler, ayarlar
```

### Modüllerin sorumlulukları
- **supervisor:** Config'teki tüm kaynakları tek süreçte çalıştırır (`run_pipeline.py --db X
  --all-sources`). Bir kameranın hatası diğerlerini durdurmaz; `supervisor.restart_delays_s`
  aralıklarıyla yeniden kurulur. Dosya kaynağı bitince kamera "finished" olur.
- **ingest:** Ayrı thread'de kare okur, FPS sınırlar, canlı kaynakta yeniden bağlanır.
  Canlı kaynakta analiz saati duvar saatine sabitlenmiş monotonik saattir (saat geri alınsa da
  süreler bozulmaz) ve tüketici geride kalırsa en yeni kare tutulur. Dosya kaynağında zaman
  videonun PTS'idir, `max_fps` video zamanına göre örnekler, kare atlanmaz;
  `realtime=False` beklemeden deterministik tekrar oynatma sağlar.
- **vision:** YOLO-Pose (`yolo11n-pose` varsayılan) ile kişi bbox'ı ve 17 COCO keypoint'i,
  ByteTrack ile track ID. Ortak COCO nesne modeli VEHICLE ve UNATTENDED arasında paylaşılır.
  FP16 (`model.half`) ve `.onnx`/`.engine` ağırlıkları desteklenir.
- **analysis:** `TrackBuffer` ve dedektörler. Track tabanlı dedektörler yalnızca keypoint/bbox
  dizileri üzerinde çalışır, piksele erişmez; bu sayede sentetik verilerle test edilir.
  `analysis/runtime.py`: `FrameContext`, `CandidateProducer`, `ScheduledProducer`
  (pahalı modeller `detectors.<x>.interval_s` aralığıyla çalışır, ara karelerde son sonuç
  kullanılır). Yeni olay türü `CandidateProducer` olarak eklenir; pipeline'a `if` bloğu eklenmez.
- **alerts:** Zamansal doğrulama (son `n` pencerenin en az `k`'sı, `alerts.per_type` ile türe
  özel ve `min_duration_s`), cooldown, önem artışı, olay yaşam döngüsü (`last_seen_at`,
  `ended_at`) ve durum makinesi. Yeniden başlatmada açık olayların cooldown'u DB'den geri yüklenir.
- **storage:** SQLite + SQLAlchemy (WAL, busy timeout). **Repository katmanı dışındaki kod
  doğrudan SQL yazmaz.** Olay yazımı ayrı thread'de; güncellemeler
  `storage.event_update_interval_s` aralığıyla checkpoint'lenir, önem artışı ve bitiş hemen
  yazılır. Olay kaydı ile outbox kaydı aynı transaction'dadır. Eski DB'ler açılışta
  yıkıcı olmayan şekilde migre edilir.
- **privacy:** Saklama süresi temizliği ve audit log yardımcıları.
- **api:** FastAPI, API anahtarı ile yetkilendirme (`operator` | `admin`).
  - `GET /events`, `GET /events/{id}`, `PATCH /events/{id}/status`, `GET /events/{id}/snapshot`
  - `GET/POST /users` (yalnızca admin)
  - `WS /ws/alerts`: outbox'u bağlantı başına imleçle okur; `?after=<outbox_id>` ile kaldığı
    yerden devam; varsayılan olarak henüz kimseye ulaşmamış en eski bildirimden başlar.
    Mesaj = `EventOut` + `message_type` (`event.created` / `event.updated` /
    `event.status_changed`) + `outbox_id`.
  - `GET /health` (canlılık), `GET /health/ready` (DB, kamera güncelliği, yazım hatası,
    iletilmemiş bildirim; yetki istemez), `GET /runtime` (kamera metrikleri; operatör).
  - Arka plan bakım görevi: süresi dolan `YENI` olayları `ZAMAN_ASIMI` yapar, saklama temizliği.
- **dashboard:** Streamlit. Canlı önizleme (MJPEG), olay listesi, doğrulama butonları,
  metrikler, sistem sayfası, bölge ve teneffüs ayarları (`configs/overrides.yaml`, pipeline
  sıcak yeniler).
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
- `sqlalchemy` + SQLite
- `pytest`, `ruff`
- Paket yönetimi: `pyproject.toml`; Docker / docker-compose dosyaları mevcut

> Not: Ultralytics AGPL-3.0 lisanslıdır. Ticari veya kapalı kaynak dağıtıma geçmeden önce
> lisans yeniden değerlendirilmelidir. README'de belirtilmiştir.

## 6. Dizin Yapısı

```
SI School Security/
├── CLAUDE.md, README.md, pyproject.toml, Dockerfile, docker-compose.yml
├── configs/
│   ├── default.yaml           # kaynaklar, bölgeler, eşikler, saat çizelgesi, saklama, supervisor
│   ├── demo.yaml              # UR Fall demo bölgesi
│   └── overrides.yaml         # panelin yazdığı sıcak ayarlar (opsiyonel)
├── src/safeschool/
│   ├── config.py, config_watcher.py, logging_setup.py, __main__.py
│   ├── pipeline.py            # tek kameralı orkestratör + build_* fabrikaları
│   ├── supervisor.py          # çoklu kamera denetleyicisi
│   ├── maintenance.py         # zaman aşımı + saklama bakımı
│   ├── ingest/video_source.py
│   ├── vision/                # pose_detector, tracker, object_detector, weapon_detector,
│   │                          # smoke_fire_detector, hand_crops
│   ├── analysis/              # track_buffer, geometry, smoothing, runtime,
│   │   │                      # pose_fight_classifier, fight_volume, weapon_posture
│   │   └── detectors/         # base, intrusion, fall, fight, fight_volume, crowd, weapon,
│   │                          # vehicle, climb, panic, unattended, smoke_fire
│   ├── alerts/                # models, manager
│   ├── privacy/retention.py
│   ├── storage/               # db, repository, event_writer
│   └── api/                   # main, auth, schemas, mjpeg_stream, routes/
├── dashboard/app.py
├── scripts/                   # run_pipeline, evaluate*, train_*, mine/split veri, benchmark
├── tests/unit/
├── runs/                      # eğitilmiş ağırlıklar (git'e girmez)
└── data/                      # git'e girmez: raw/, samples/, labels/, db/, events/
```

## 7. Veri Modeli (SQLite)

- `events`: id, event_key (kalıcı anahtar), camera_id, event_type, severity, status, score,
  started_at, last_seen_at, ended_at, created_at, updated_at, zone_name, track_ids (JSON),
  snapshot_path, details (JSON: tetikleyen ölçümler), model_version, config_hash,
  zone_version, pipeline_run_id
- `event_outbox`: id, event_id, message_type, created_at, published_at
- `runtime_status`: camera_id, pipeline_run_id, last_frame_at, frames_processed,
  dropped_frames, last_inference_ms, last_frame_latency_ms, event_queue_depth,
  event_write_failures, updated_at
- `audit_log`: id, user, action, event_id (nullable), timestamp, meta (JSON)
- `users`: id, username, role (`operator` | `admin`), api_key_hash

Hiçbir tabloda yüz, kimlik, öğrenci adı veya kalıcı kişi tanımlayıcısı bulunmaz.

## 8. Konfigürasyon

Tüm eşikler, süreler, bölgeler ve saat çizelgeleri `configs/default.yaml` dosyasındadır.
**Koda sabit sayı (magic number) gömülmez.** Bölümler:

- `sources`: id, uri (webcam index / dosya / rtsp://), max_fps
- `model`: pose ağırlığı, conf, device, half, keypoint yumuşatma
- `zones`: normalize poligonlar, kamera, aktif saatler
- `schedule`: okul saatleri, teneffüs aralıkları (`break_times`)
- `detectors.<tür>`: türe özel eşikler; görüntü modellerinde `model_weights`, `conf`, `interval_s`
- `alerts`: `confirm_k`, `confirm_n`, `cooldown_s`, `timeout_min`, `per_type`
- `privacy`, `retention.days`
- `maintenance`: bakım ve overrides yoklama aralığı
- `storage`: yazım kuyruğu, checkpoint aralığı, runtime raporu, bayat kamera eşiği, outbox yoklama
- `supervisor`: `restart_delays_s`, `max_restarts`

Mesafe ve hız eşikleri **piksel değil, kişinin bbox yüksekliğine göre normalize** edilir.
Böylece kameraya uzak ve yakın kişiler için aynı eşik çalışır.

## 9. Başarı Kriterleri

| Metrik | Hedef | Ölçülen |
|---|---|---|
| FALL recall / precision | ≥ %85 / ≥ %80 | %100 / %100 (UR Fall demo, tek video) |
| FIGHT recall / precision | ≥ %75 / ≥ %70 | %72,0 / %83,2 (RWF-2000 val) |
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

### Sıradaki mühendislik işleri
- Kameralar arası ortak poz modeli ve GPU'da toplu çıkarım (ByteTrack'i model nesnesinden ayırmak gerekir)
- Yük altında öncelik politikası (öneri: FALL/IMMOBILE/FIGHT/WEAPON/SMOKE_FIRE korunur,
  VEHICLE/UNATTENDED/CROWD seyrekleşir — öncelik listesi kullanıcıyla netleştirilecek)
- Alembic ile sürümlü migrasyon; DB URL'nin config'ten seçilmesi (SQLite varsayılan,
  PostgreSQL seçeneği)
- Yerel `/metrics` (Prometheus formatı), bayat kamera watchdog'u, olay → panel gecikmesi ölçümü
- Replay regresyon testleri (kayıtlı video + etiket, `realtime=False`)
- Panelin `/health/ready`, `/runtime` ve outbox WebSocket'ini kullanması; çoklu kamera görünümü
- Ultralytics `half` parametresinin kullanımdan kalkması (`quantize`'a geçiş)
- Reverse proxy ile TLS, istek sınırlama, API anahtarı döndürme; Docker uçtan uca testi
- Edge AI (Jetson Orin Nano) üzerinde ONNX/TensorRT profili

### Veri veya eğitim bekleyenler
- FIGHT recall %72 → %75 (eğitim ertelendi, tarih belirsiz)
- WEAPON olay düzeyinde gerçek video testi (giriş kamerası)
- SMOKE_FIRE zor negatif testi (buhar, toz, gün batımı, kırmızı nesneler)
- CROWD, CLIMB, PANIC, VEHICLE, UNATTENDED için gerçek video değerlendirmesi
- Saha pilotu (KVKK aydınlatma metni, veli onamı, MEB/okul izni)
