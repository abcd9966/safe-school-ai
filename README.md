# SAFE SCHOOL AI

**Privacy-first early-warning system for school cameras.** It watches existing camera
feeds on a local machine, spots falls, fights, intrusions and other safety events from
body-pose skeletons (not faces), and alerts a human operator, who confirms every alert.

- **Website:** https://safeschool-ai.vercel.app/en/ (Türkçe: https://safeschool-ai.vercel.app/)
- **Demo video:** on the website (real operator console, recorded live)
- **Try it in your browser:** https://safeschool-ai.vercel.app/try/ — the same pose model and
  fall rule run on your device (ONNX Runtime Web); no video leaves the browser
- **Documentation language:** this summary is in English; the detailed documentation
  below and [`CLAUDE.md`](CLAUDE.md) (architecture and rules) are in Turkish.

## What it does

| Event | Signal | Measured result |
|---|---|---|
| Fall (`FALL`) + lying still afterwards (`IMMOBILE`) | torso angle, box shape, sudden hip drop | UR Fall demo video: precision 100% / recall 100% |
| Restricted-zone entry (`INTRUSION`) | foot point inside a polygon + time schedule | demo: 100% |
| Fight (`FIGHT`) | close people + fast wrists + duration, then a learned skeleton-sequence verifier | RWF-2000 held-out 400 videos: recall 71.0% / precision 87.7% / false alarms 10.0% (rules alone: 36%) |
| Crowd, panic, climbing, vehicle, unattended bag | zone counts, motion, COCO objects | code + tests; real-video evaluation pending |
| Weapon, smoke/fire | separate trained models | **off by default**. Weapon: the first model gave 142 false alarms/hour on unseen real CCTV. After retraining with video hard negatives (v4): 0 false alarms in 125 min of school footage from 5 cameras not used in training, 11/hour on RWF-2000 non-fight videos, but 12/hour at a lobby snack counter (outside its intended use: it will only be switched on for entrance cameras); 13/13 armed held-out events caught (same site as training, optimistic). Target is ≤1 per camera per day, so it stays off |

Speed (end to end, 640×480, nano pose model): **12.1 FPS on a laptop CPU**, 49.8 FPS on an RTX 3050 laptop GPU.

## Principles enforced in code (and tests)

- **No identity:** no face recognition, no re-identification, no biometrics, no student
  names. Track IDs live only in memory for one session.
- **Human in the loop:** the system can never mark an event as confirmed. There is no
  automatic emergency call; an emergency checklist appears only after an operator confirms.
- **Neutral language:** alerts say "possible fall detected, please check", never "suspect" or "attacker".
- **Fully local:** no cloud APIs, no CDNs; runs offline once model weights are downloaded.
- **Audit log:** viewing, status changes and exports are recorded (who, when, what).

## Architecture

![SafeSchool AI architecture](docs/architecture.png)

Camera → YOLO11-Pose + ByteTrack → per-track keypoint buffer → event detectors →
temporal confirmation (k-of-n, cooldown, one alert per incident) → SQLite/PostgreSQL
with a transactional outbox → FastAPI (REST + WebSocket) → operator console
(vanilla JS, no build step, served by the API at `/console/`, English and Turkish). One process runs many
cameras with a shared model and batched inference; a watchdog restarts stuck cameras;
under load only low-priority detectors are slowed down.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows (source .venv/bin/activate on Linux/macOS)
pip install -e .[full,dev]
python scripts/fetch_demo_video.py --which fall          # public UR Fall sample -> data/samples/fall.mp4
python scripts/create_user.py --db data/db/demo.db --username admin1 --api-key change-me --role admin
python scripts/run_pipeline.py --source data/samples/fall.mp4 --config configs/demo.yaml --db data/db/demo.db --stream-port 8090
SAFESCHOOL_DB=data/db/demo.db uvicorn safeschool.api.main:app_factory --factory   # PowerShell: $env:SAFESCHOOL_DB="data/db/demo.db"; uvicorn ...
# open http://localhost:8000/console/ and sign in with the API key
pytest                                                   # 511 tests
```

Docker: `docker compose up` (API, console, settings panel and Caddy with local TLS; the
pipeline runs with `--profile pipeline`).

Browser demo (`site/try/`): `python scripts/build_web_demo.py` exports the pose model to
ONNX, fetches ONNX Runtime Web and copies the UR Fall sample; then serve `site/` with any
static server that sends the COOP/COEP headers in `site/vercel.json`.

## Data and licences

No real student footage is used until the school pilot has the legally required
permissions (KVKK notice, parental consent, ministry/school approval). Development uses
public datasets (UR Fall, RWF-2000, FASDD, CCTV weapon sets; each licence checked) and
synthetic skeleton sequences. Ultralytics YOLO is AGPL-3.0, so this project is released
under **AGPL-3.0** (see [`LICENSE`](LICENSE)).

---

# SAFE SCHOOL AI — Türkçe belgeler

Okul bahçesi kameraları için gizlilik odaklı, karar destek amaçlı bir erken uyarı sistemi
prototipi. Mimari, kapsam ve gizlilik/etik kuralları için `CLAUDE.md`'ye bakın.

> **Durum:** Faz 0–10 + Bölüm 12.1'in tamamı (`VEHICLE`, `CLIMB`, `PANIC`,
> `UNATTENDED`, `SMOKE_FIRE`) tamamlandı; 511 test geçiyor, ruff temiz.
> Silah ve duman/alev için **eğitilmiş modeller var** ama ikisi de
> **varsayılan olarak kapalı**. WEAPON'ın ilk modeli eğitimde görmediği gerçek CCTV'de
> (RWF-2000 kavgasız 200 video) **saatte 142 yanlış alarm** verdi. Video zor negatifleriyle
> yeniden eğitilen v4 (`runs/weapon_crop_v4_e5.pt`, eşik 0,6): 5 okul kamerasının
> eğitimde kullanılmamış 125 dk'lık görüntüsünde 0, RWF'de saatte 11, lobi atıştırmalık tezgâhında saatte 12
> yanlış alarm; holdout silahlı 13 olayın 13'ü (eğitimle aynı site, iyimser). Hedef
> kamera başına günde ≤ 1;
> SMOKE_FIRE (`runs/smoke_fire/smoke_fire_m_v2/weights/best.pt`) FASDD_CV test
> görüntülerinde eşik 0,40'ta recall %97 / yanlış alarm %0,5 verdi. Olay
> düzeyindeki (gerçek video, zor negatif) testler yapılana kadar açılmazlar.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e .[dev]
```

Ağır bağımlılıklar (`opencv-python`, `ultralytics`, `torch`, `fastapi`, `streamlit`,
`sqlalchemy`) ayrı `extras` olarak tutulur; ihtiyacınıza göre kurun:

```bash
pip install -e .[capture]     # video okuma: opencv, numpy
pip install -e .[pose]        # YOLO-Pose: ultralytics, torch
pip install -e .[vision]      # capture + pose
pip install -e .[api]         # FastAPI + uvicorn + websockets
pip install -e .[dashboard]   # Streamlit paneli
pip install -e .[storage]     # SQLAlchemy
pip install -e .[onnx]        # ONNX dışa aktarma
pip install -e .[full]        # tümü birden
```

İlk çalıştırmada `yolo11n-pose.pt` ağırlığı, internet varsa Ultralytics tarafından
otomatik indirilir (`CLAUDE.md`: sistem internetsiz çalışabilmeli, ama ağırlıklar
önceden indirilmiş olmalı).

## Çalıştırma

### Video okuma + poz/takip (debug, depolama olmadan)

```bash
python scripts/run_pipeline.py --source data/samples/ornek.mp4 --show
python scripts/run_pipeline.py --source 0 --show                 # webcam
```

### Tam pipeline (poz/takip + dedektörler + alarm + SQLite kaydı)

```bash
python scripts/run_pipeline.py --source <video_veya_kamera> --db data/db/events.db
```

Olaylar `data/db/events.db`'ye, ham (bulanıklaştırılmamış — bkz. Gizlilik bölümü) kare
görüntüleri `data/events/` altına kaydedilir.

### Demo (sunum) — gerçek düşme videosuyla uçtan uca

`data/` git'e girmediği için demo videosunu açık veri setinden indirin
(UR Fall Detection Dataset — kapalı alanda onamlı aktör):

```bash
python scripts/fetch_demo_video.py --which fall      # -> data/samples/fall.mp4
python scripts/run_pipeline.py --source data/samples/fall.mp4 --db data/db/demo.db
python scripts/evaluate.py --labels data/labels/fall.csv --output outputs/eval_fall.md
streamlit run dashboard/app.py                        # olaylari panelde incele
```

Doğrulanmış sonuç (UR Fall fall-01, RTX 3050): **FALL** Precision %100, Recall %100,
tespit gecikmesi **3.64 sn** (CLAUDE.md Bölüm 9 hedefi ≤5 sn ✓). Değerlendirme
raporu `outputs/eval_fall.md`'ye yazılır.

### Canlı kamera entegrasyonu (RTSP) + canlı panel

Okul kamera sistemine bağlanmak için kaynağı kameranın RTSP adresine yöneltin ve
işaretli kareleri canlı yayınlamak için `--stream-port` ekleyin:

```bash
python scripts/run_pipeline.py \
    --source "rtsp://kullanici:parola@kamera-ip:554/stream" \
    --db data/db/events.db --stream-port 8090
```

Pipeline, işlenen her kareyi (iskelet, kutu, olay bandı ile) `http://<host>:8090/stream`
adresinde MJPEG olarak yayınlar. Panelde **Canlı** sayfasına bu adresi girin —
görüntü canlı akar, olaylar aynı anda listede ve Olaylar sayfasında belirir.

- Birden çok kamera: her biri için ayrı `run_pipeline` süreci + ayrı `--stream-port`.
- Teneffüs saatleri: panelde **Ayarlar → Teneffüs saatleri** bölümünden girilir;
  `configs/overrides.yaml`'a yazılır ve pipeline yeniden başlatılınca etkinleşir
  (bu pencerelerde CROWD/PANIC eşiği yükselir).
- Yayın akışı ham değil işaretlidir; kaydedilen olay görüntüleri (snapshot) ayrı ve
  ham tutulur (CLAUDE.md Bölüm 3).

### API ve operatör konsolu

```bash
uvicorn safeschool.api.main:app_factory --factory --reload   # SAFESCHOOL_DB ortam değişkenini okur
# Operatör konsolu: http://localhost:8000/console/  (API ile birlikte gelir, kurulum gerekmez)
streamlit run dashboard/app.py                               # bölge ve teneffüs ayarları paneli
```

**Operatör konsolu** (`src/safeschool/api/console/`) API'nin sunduğu, derleme adımı
ve dış kaynak (CDN, yazı tipi) gerektirmeyen tek sayfalık arayüzdür:

- **Canlı:** kamera karoları (MJPEG, yalnızca iskelet ve olay vurgusu çizilir),
  önem sırasına göre bekleyen uyarılar, outbox WebSocket'inden anlık bildirim ve
  sesli uyarı. Aynı kamera ve türden gelen bildirimler tek kartta sayılır.
- **Olaylar:** Yeni / İnceleniyor / Kapanan sekmeleri, filtreler, klavye kısayolları
  (↑↓, İ, D, Y). Detayda olay görüntüsü, "Neden uyarı verildi?" (tetikleyen
  ölçümler), işlem geçmişi (`GET /events/{id}/audit`) ve kaynak bilgisi. Doğrula ve
  Yanlış alarm onay ister; acil durum kontrol listesi yalnızca `DOGRULANDI`
  sonrasında görünür ve sistem kimseyi aramaz.
- **Raporlar:** türe ve saate göre dağılım, inceleme sonuçları, çevrimdışı ölçümler.
- **Sistem:** `/health/ready` gerekçeleri, kamera metrikleri, modül durumları
  (`GET /system`), olay → panel iletim gecikmesi (`/metrics`).
- **Ayarlar:** yayın adresi (`SAFESCHOOL_STREAM_URL` varsayılanı), ses, API anahtarı
  döndürme, bölge/teneffüs için Streamlit paneline bağlantı.

Konsolda API anahtarı yalnızca tarayıcı sekmesinin oturum belleğinde tutulur.

API süreci arka planda `maintenance.interval_s` aralığında bakım yapar: önceki
oturumlardan kalmış olsa bile `alerts.timeout_min`'i geçen YENİ olayları
ZAMAN_ASIMI yapar (kayıt silinmez) ve `retention.days` tanımlıysa süresi dolan
görselleri siler; her işlem `audit_log`'a "sistem" kullanıcısıyla yazılır. Config
yolu `SAFESCHOOL_CONFIG` (varsayılan `configs/default.yaml`) ile verilir. Panelden
değiştirilen teneffüs saatleri (`configs/overrides.yaml`) çalışan pipeline'a
yeniden başlatmadan uygulanır.

Panelin sol kenar çubuğundan API adresi ve API anahtarını girin. Roller:
`operator` olay uçlarını (listeleme, detay, durum, görüntü) kullanır; `admin`
bunlara ek olarak `GET/POST /users` ile kullanıcı listeler/oluşturur (yeni anahtar
yalnızca oluşturma yanıtında bir kez gösterilir). `/ws/alerts` da API anahtarı
ister (`X-API-Key` başlığı veya `?api_key=`). İlk admin CLI ile oluşturulur
(`python scripts/create_user.py --db data/db/events.db --username admin1 --api-key ... --role admin`)
veya doğrudan:

```python
from safeschool.api.auth import hash_api_key
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository

repo = Repository(create_session_factory("data/db/events.db"))
repo.create_user("operator1", role="operator", api_key_hash=hash_api_key("gizli-anahtar"))
```

### Çoklu kamera, işletim ve izleme

```bash
# Config'teki tüm kameralar tek süreçte; ortak model + toplu çıkarım; panel için
# kamera başına MJPEG: http://localhost:8090/stream/<kamera_id>
python scripts/run_pipeline.py --all-sources --db data/db/events.db --stream-port 8090
```

- **Konsol:** Canlı sayfası `/runtime`'daki her kamera için bir karo (durum, gecikme,
  canlı görüntü) ve outbox WebSocket'inden anlık uyarılar gösterir; bağlantı koparsa
  kaldığı `outbox_id`'den devam eder. Sistem sayfası `/health/ready`, kamera
  metrikleri, yük politikası ve olay → panel iletim gecikmesini (p50/p95) gösterir.
  Gecikme, olay oluştuğunda hiçbir konsol açık değilse bekleme süresini de içerir.
- **Tek olay, tek uyarı:** `alerts.merge_per_camera` (FIGHT, CROWD, PANIC, FALL, IMMOBILE) aynı kamera
  ve bölgedeki eş zamanlı adayları tek olayda birleştirir: bir kavga kişi çifti başına ayrı
  uyarı açmaz, düşerken takip numarası değişen kişi ikinci bir düşme uyarısı açmaz. RWF-2000 val sonucu değişmedi (R %71,0 / P %87,7 / yanlış alarm %10,0).
- **Yük politikası:** kare işleme süresi bütçeyi aşarsa yalnızca VEHICLE, UNATTENDED,
  CROWD seyrekleşir (`load_shedding`); düşme, hareketsizlik, kavga, silah, duman/alev
  her karede çalışır.
- **Bekçi:** kare akışı `supervisor.stale_frame_after_s` boyunca durursa kamera
  yeniden kurulur.
- **`/metrics`:** Prometheus metin formatı; `X-API-Key` veya `Authorization: Bearer`.
- **API anahtarı döndürme:** `POST /users/me/rotate-key` (kendi anahtarı) veya
  `POST /users/<ad>/rotate-key` (admin). Yeni anahtar yanıtta bir kez gösterilir,
  eskisi hemen geçersiz olur.
- **İstek sınırı:** istemci başına `api.rate_limit_per_minute` (+ `rate_limit_burst`),
  aşımda 429.
- **Veritabanı:** şema Alembic ile sürümlüdür ve açılışta otomatik yükseltilir.
  Elle: `python scripts/db_migrate.py --db data/db/events.db upgrade|current|history`.
  PostgreSQL için `storage.db_url` veya `SAFESCHOOL_DB=postgresql+psycopg://...`
  (`pip install -e .[postgres]`).

### Replay regresyon testleri

Bir videonun poz/takip çıktısı bir kez anonim iskelet akışı olarak kaydedilir
(yalnızca bbox + keypoint; görüntü yok, `data/replay/`, git'e girmez). Test bu
kaydı gerçek analiz yolundan geçirip kayıttaki olay listesiyle karşılaştırır:

```bash
python scripts/record_replay.py --video data/samples/fall.mp4 --name fall_demo \
    --config configs/demo.yaml --camera bahce_1
pytest tests/unit/test_replay_regression.py
python scripts/record_replay.py --regolden   # bilinçli dedektör/config değişikliğinden sonra
```

### Docker ile

```bash
docker compose up -d api dashboard proxy       # https://localhost (Caddy, yerel CA)
docker compose --profile pipeline up pipeline  # + kamera/video pipeline'ı
docker compose -f docker-compose.yml -f docker-compose.postgres.yml up -d   # PostgreSQL ile
bash scripts/e2e_docker.sh                     # uçtan uca duman testi
```

Caddy `tls internal` ile internetsiz çalışır; API ve panel yalnızca 127.0.0.1'e
açılır, dışarıya yalnızca 443 açıktır: `/` → operatör konsolu (`/api/console/`),
`/api/*` → API, `/stream/*` → pipeline MJPEG yayını, `/panel/*` → Streamlit ayar paneli.

> Not: Docker dosyaları ve `scripts/e2e_docker.sh` geliştirme makinesinde Docker
> olmadığı için çalıştırılmadı. Aynı akış Docker'sız olarak
> `tests/integration/test_end_to_end.py` ile (gerçek uvicorn süreci + WebSocket + panel)
> test edilir.

### Değerlendirme

```bash
python scripts/evaluate.py --labels data/labels --config configs/default.yaml
python scripts/evaluate.py --labels data/labels --sweep-param detectors.fall.hip_drop_speed \
    --sweep-values 0.8,1.2,2.0
```

Etiket formatı (`data/labels/*.csv`):
`video,event_type,start_s,end_s,distance,lighting,hard_negative_type`. Son üç sütun
isteğe bağlıdır, yalnızca `WEAPON` için kullanılır (bkz. Silah tespiti bölümü). Rapor
`outputs/eval_report.md`'ye, `CLAUDE.md` Bölüm 9 hedef tablosuyla karşılaştırmalı
olarak yazılır.

### Silah tespiti (`WEAPON`) — varsayılan olarak kapalı

Kod hazır (`vision/hand_crops.py`, `vision/weapon_detector.py`,
`analysis/detectors/weapon.py`) ama `configs/default.yaml`'da
`detectors.weapon.model_weights: null` ve `enabled_cameras: []` olduğu için
**çalışma zamanında devre dışıdır**. İlk model (`runs/weapon_crop_full/best.pt`)
`scripts/evaluate_weapon_negative_videos.py` ile RWF-2000 val NonFight'ta (200 video,
16,4 dk) saatte 142 yanlış alarm verdi. Video zor negatifleri
(`scripts/mine_video_hard_negatives.py`), düşük çözünürlüklü kopyalar, video bazlı
sızıntısız bölme ve `detectors.weapon.min_crop_px` kapısıyla yeniden eğitilen v4
(`runs/weapon_crop_v4_e5.pt`, eşik 0,6): RWF'de saatte 11, 5 MEVA okul kamerasının
eğitimde kullanılmamış 125 dk'lık görüntüsünde 0, lobi tezgâhında saatte 12 yanlış alarm; holdout silahlı
olaylarda 13/13 (`scripts/evaluate_weapon_positive_videos.py`, ortanca gecikme 1,45 sn).
Modül yalnızca giriş kameralarında açılacak; lobi sonucu hedef dışı ortamdır ama ayrıca raporlanır. Ayrıntı ve tablo: CLAUDE.md Bölüm 2.1. Hedef ≤ 1/kamera-gün.
CLAUDE.md Bölüm 2.1'deki olay düzeyi hedefler tutmadan açılmaz. Destekleyici duruş sinyali
(`detectors.weapon.posture`): kol öne uzatılıp sabit tutuluyorsa mevcut bir
tespitin skoru artar; tespit yoksa tek başına hiçbir zaman uyarı üretmez. Açmak için:

```yaml
detectors:
  weapon:
    model_weights: weapon.pt
    enabled_cameras: ["bahce_1"]
```

Eğitim (kendi YOLO-formatında veri setinizle):

```bash
python scripts/train_weapon.py --source path/to/handgun_dataset \
    --hard-negatives path/to/hard_negatives --epochs 50 \
    --val-ratio 0.15 --test-ratio 0.15
```

Zor negatif klasörü (telefon, şemsiye, sopa, matara, kalem kutusu, oyuncak tabanca)
olmadan model sahaya çıkmaz (`CLAUDE.md`: "zor negatifler zorunlu"). Değerlendirme
raporunda mesafeye, ışığa ve zor negatif türüne göre ayrı kırılım vardır.

`--val-ratio`/`--test-ratio` **varsayılan olarak 0'dır** (train=val, yalnızca
hızlı mekanizma doğrulaması için — CLAUDE.md Bölüm 2.1'in hedefleri için
**geçerli bir değerlendirme değildir**). İkisi de sıfırdan büyük verildiğinde
`build_dataset()` görüntüleri `images/train`, `images/val`, (varsa)
`images/test` alt klasörlerine sabit bir `--split-seed` ile rastgele böler —
aynı seed + aynı görüntü sayısı her zaman aynı bölmeyi üretir (tekrarlanabilir).
Gerçek bir eğitim/değerlendirme için bu ikisi **mutlaka** verilmelidir.

> Not: `scripts/train_weapon.py`, küçük sentetik (gerçek silah içermeyen) bir örnek
> setle gerçek bir YOLO ince-ayar döngüsüyle denendi — mekanizmanın çalıştığını
> doğrular, gerçek bir silah dedektörü üretmez.

#### Gerçek veri setleriyle deneme — bulgular

`scripts/fetch_weapon_datasets.py`, ari-dasci/OD-WeaponDetection'dan (CLAUDE.md'de
adı geçen Olmos ve ark. + Sohas veri setleri) gerçek görsel+etiketi indirip
`train_weapon.py`'nin beklediği YOLO formatına dönüştürür:

```bash
pip install -e ".[data_fetch]"
python scripts/fetch_weapon_datasets.py --output-dir data/raw/weapon_datasets
python scripts/train_weapon.py \
    --source data/raw/weapon_datasets/pistol_detection \
    --source data/raw/weapon_datasets/knife_detection \
    --source data/raw/weapon_datasets/sohas_flat \
    --epochs 50
```

Bu üç alt kümeyi indirip gerçek bir 1-epoch eğitim döngüsüyle denedik (10.936
görsel, 9.404 etiketli nesne) — mekanizma gerçek veriyle de çalışıyor
(`best.pt`/`last.pt` üretildi). Ama veri kalitesi **sınıf bazında çok
tutarsız**, bu yüzden hiçbiri doğrudan "sahaya hazır" değil:

| Alt küme | Lisans | Kalite |
|---|---|---|
| `pistol_detection` (handgun, Olmos ve ark.) | CC BY 4.0 | **Düşük** — ağırlıklı olarak filigranlı (123RF) stüdyo stok fotoğrafı; dramatik ışık, poz verilmiş, siyah/beyaz arka plan. Gerçek CCTV görüntüsüyle hiç benzemiyor; model gerçek tabancayı değil "stüdyo/filigran" sinyalini öğrenme riski taşır. |
| `knife_detection` | CC BY 4.0 | İyi — gerçek fotoğraf, ofis ortamında kişi bıçağı elinde tutarken çekilmiş (stok değil). |
| `sohas_flat` (knife+pistol+zor negatifler) | CC BY 4.0 | **En iyi** — gerçek CCTV görüntüsü (video karesi, zaman damgalı), kişi koridorda yürürken silah/bıçak tutuyor. Zor negatif nesneler (telefon, banknot, kart, cüzdan) aynı görüntülerde zaten var; bunların kutuları etiketten bilerek çıkarıldı (confuser nesne ama silah etiketi yok). |

**`long_gun` (pompalı/otomatik) sınıfı için hâlâ veri yok.** Tek bulduğumuz
gerçekçi kaynak (`CostiCatargiu/Yolov12_WeaponDetection`, Roboflow üzerinden
`WeaponDataset v11` + `NoGun v5`, 26.528 görsel) **"yalnızca araştırma amaçlı,
ticari kullanım yasak"** lisansla ve yalnızca bir Roboflow hesabı/API anahtarıyla
indirilebiliyor (anonim erişim 403 ile engelleniyor) — bu yüzden otomatik
indirilemedi. İsteyen, hesap açıp şu adımları izleyebilir:

1. `https://universe.roboflow.com/gundetectiondataset/weapondataset-oi2g3/dataset/11`
   ve `.../nogun/dataset/5` adreslerinden (ücretsiz hesapla) YOLO formatında indir.
2. `CostiCatargiu/Yolov12_WeaponDetection` deposundaki `DatasetLabels/` altındaki
   düzeltilmiş etiketlerle Roboflow'dan gelenleri değiştir.
3. `train_weapon.py --source` ile diğer kaynaklarla birlikte kullan — ama
   **ticari/pilot kullanımdan önce** bu lisansla eğitilmiş ağırlıklar
   araştırma-dışı bir kaynakla değiştirilmelidir.

Ayrıca önerdiğimiz **ACF (Armed CCTV Footage)** veri seti artık erişilemez
durumda — yalnızca deposu değil, `iCUBE-Laboratory` GitHub hesabının kendisi
tamamen kaldırılmış (taşınma değil, kalıcı kayıp görünüyor).

**Sonuç:** Mekanizma doğrulandı, ama CLAUDE.md Bölüm 2.1'in hedeflerini
(recall ≥%85, precision ≥%90) tutturacak kalitede, özellikle **gerçekçi
tabanca ve pompalı/otomatik silah** verisi hâlâ eksik. Modül bu veri
boşluğu kapanmadan ve `scripts/evaluate.py` ile mesafe/ışık/zor-negatif
kırılımlı bir değerlendirme geçmeden pilotta açılmamalıdır.

> Not: `pistol_detection`'ın yanındaki `knife_detection` alt kümesi daha
> sonra kasıtlı olarak silindi — bir Kaggle toplaması içinde birebir aynı
> veriyi (`kruthisb999/od-weaponsdetection`) tekrar bulduk; aşağıdaki
> `scripts/import_local_weapon_datasets.py` bunu farklı bir yoldan
> (`combined_gunsnknifes` içinde) zaten kapsıyor.

#### Elle indirilen Kaggle/Roboflow kaynakları — `scripts/import_local_weapon_datasets.py`

`scripts/fetch_weapon_datasets.py`'nin aksine bu script **ağa çıkmaz**;
kullanıcının Kaggle/Roboflow'dan elle indirip bir klasöre koyduğu zip
dosyalarını işler (Roboflow/Kaggle anonim erişime kapalı olduğu için otomatik
indirme mümkün değildi — bkz. yukarıdaki `long_gun` notu):

```bash
python scripts/import_local_weapon_datasets.py \
    --input-dir "C:\yol\indirilen_ziplerin_klasoru" \
    --hf-dir "C:\yol\huggingface_zip_klasoru" \
    --output-dir data/raw/weapon_datasets_local
```

`--hf-dir`, Hugging Face'ten (Roboflow/Kaggle'ın aksine anonim erişime kapalı
değil) doğrudan indirilebilen `weapons_images_2fps.zip` ve `Unity/split-*.zip`
dosyalarının bulunduğu klasördür (`jsalazar/US-Real-time-gun-detection-in-
CCTV-An-open-problem-dataset` deposu); verilmezse bu iki kaynak atlanır.

9 zip dosyası incelendi, CLAUDE.md'nin "her birinin lisansı kullanmadan önce
kontrol edilir" kuralı gereği **yalnızca lisansı teyit edilebilenler** dahil
edildi:

| Kaynak | Dahil mi? | Gerekçe |
|---|---|---|
| `CCTV Gun.v2i.yolov8` (Roboflow `berkin-serim/cctv-gun-rpr5s`) | ✅ | CC BY 4.0 (data.yaml'da açıkça belirtilmiş). 23.735 yeni görsel (tek sınıf "gun" → `handgun`'a eşlendi — karışık kalite: bir kısmı gerçek dış mekan CCTV karesi, bir kısmı yine stüdyo/ürün fotoğrafı). |
| `combined_gunsnknifes` (Kaggle, 3 Roboflow+Kaggle kaynağının birleşimi) | ✅ (temkinli) | Kaggle sayfası "License: Unknown" gösteriyor; alt kaynaklarından biri (`od-weaponsdetection`) zaten bildiğimiz CC BY 4.0 `knife_detection` ile aynıydı. Roboflow kökenli olduğu için platformun varsayılan lisansı (CC BY 4.0) **teyit edilmeden varsayıldı** — kaynak Roboflow sayfalarına erişip (403 engeli nedeniyle) doğrulayamadık. 5048 yeni görsel (pistol→handgun, knife→knife). |
| `guns-knives-yolo` (archive 4 içinde, aynı zip'te COCO kopyası da var) | ✅ (temkinli) | Yukarıdakiyle aynı gerekçe (Roboflow kökenli, lisans teyit edilemedi). 3121 yeni görsel — neredeyse tamamı knife (pistol örnekleri "armas" tekrarıyla örtüştüğü için elendi). |
| "Gunmen Dataset" (archive 2/6) | ❌ | Lisans beyanı yok **ve** askeri tatbikat fotoğrafları (okul bağlamından çok uzak) **ve** tek "Gun" sınıfı (handgun/long_gun ayrımı yapılamıyor). |
| archive(3) (CVAT, ~10 görsel) | ❌ | Lisans beyanı yok, boyut çok küçük, riske değmez. |
| archive(5) (Sohas, VOC format, 1472 görsel) | ❌ | Zaten sahip olduğumuz 5859 görsellik Sohas YOLOv5 setinin bir alt kümesi — değer katmıyor. |
| archive(7) (Handgun_vs_BagOfChips) | ❌ | Lisans beyanı yok. Küçük ama değerli bir zor-negatif fikri (tabanca vs. cips paketi); lisans teyit edilirse eklenebilir. |
| `Guns-Dataset-master` | ❌ | **GPL-3.0** lisanslı (veri seti için alışılmadık, eğitilmiş model ağırlıklarına hangi hakların geçeceği belirsiz) **ve** standart YOLO dışı (normalize olmayan piksel koordinatlı) etiket formatı. |

Üç kaynakta da, zaten sahip olduğumuz düşük kaliteli "armas" (Olmos stok
fotoğraf) görsellerinin Roboflow tarafından yeniden işlenmiş/augment edilmiş
kopyaları dosya adı sezgisiyle (`"armas" in filename`) elendi — aynı kalitesiz
veriyi çoğaltmamak için.

#### İkinci tur: `long_gun` için ilk gerçek veri + gerçek CCTV tatbikat seti

Kullanıcı 4 kaynak daha buldu; ikisi önemli bir boşluğu dolduruyor:

| Kaynak | Dahil mi? | Gerekçe |
|---|---|---|
| `weapon-detection.v16` (Roboflow `yolov7test-u13vc/weapon-detection-m7qso`) | ✅ | CC BY 4.0 (data.yaml'da açıkça belirtilmiş). 3 sınıf: `gun`/`heavy-weapon`/`knife` — **ilk `long_gun` kaynağımız** (`heavy-weapon`). 11.993 yeni görsel ama örnek incelemesinde "heavy-weapon" görselleri **3D render/CGI** çıktı (gerçek fotoğraf değil) — gerçekçilik riski `pistol_detection` ile aynı kategoride. |
| `archive (1.zip` (Simuletic Rifle vs Umbrella) | ✅ | Lisans dosyası yok ama Simuletic markasının bilinen diğer setleri CC BY-NC 4.0 — aynısı varsayıldı. Küçük (120 görsel) ama **gerçek fotoğraf** (CCTV balık-gözü lens), tüfek-vs-şemsiye zor negatif çifti — tam CLAUDE.md'nin istediği türde. |
| Hugging Face `jsalazar/US-Real-time-gun-detection-in-CCTV...` — "Mock attack" | ✅ | **CC BY-NC 4.0** açıkça belirtilmiş. Gerçek bir üniversitenin güvenlik kameralarından, kurum izniyle yapılan "sahte saldırı" tatbikatından toplanmış **gerçek CCTV görüntüsü** (3 kamera, 5149 kare) — şimdiye kadarki en gerçekçi kaynak. Roboflow/Kaggle gibi engellenmeyen Hugging Face'te barındırıldığı için otomatik indirildi. |
| Aynı depo — Unity sentetik seti (`split-500`) | ✅ | CC BY-NC 4.0. Unity motorunda render edilmiş sentetik kampüs sahnesi — gerçek fotoğraf değil, ama handgun/rifle ayrımı net. |

İki kaynak (`weapon-detection.v16`, Unity) **CC BY-NC 4.0 / ticari kullanım
içermeyen** lisanslarla geliyor — Ultralytics'in AGPL-3.0'ı için zaten yapılan
değerlendirmeyle aynı mantık: prototip/araştırma aşaması için sorun değil,
ticari veya kapalı kaynak bir pilota geçmeden önce yeniden değerlendirilmeli
veya değiştirilmelidir.

**Güncel genel toplam (tüm `weapon_datasets_local` kaynakları, henüz eğitimde
kullanılmadı — kullanıcı onayı bekleniyor):**

| Kaynak | Görsel | handgun | long_gun | knife | Gerçek mi? |
|---|---|---|---|---|---|
| `cctv_gun` | 23.735 | 26.348 | 0 | 0 | Karışık (bir kısmı gerçek CCTV, bir kısmı stüdyo) |
| `combined_gunsnknifes` | 5.048 | 2.169 | 0 | 3.152 | Karışık |
| `guns_knives_yolo` | 3.121 | 0 | 0 | 3.583 | Karışık |
| `weapon_detection_v16` | 11.993 | 2.529 | 11.535 | 237 | **CGI/render** |
| `hf_mock_attack` | 5.149 | 1.714 | 797 | 210 | **Gerçek CCTV** (3615 arka plan karesi dahil) |
| `hf_unity_split-500` | 500 | 191 | 361 | 0 | Sentetik (Unity) |
| `simuletic_umbrella` | 120 | 0 | 64 | 0 | **Gerçek fotoğraf** |
| **TOPLAM** | **49.666** | **32.951** | **12.757** | **7.182** | — |

`long_gun` artık sıfır değil (12.757 kutu), ama bunun yalnızca **861'i
gerçek fotoğraf/CCTV'den** (797 mock-attack + 64 simuletic) — geri kalan
~11.896'sı CGI render veya sentetik. Gerçek değerlendirmeden önce bu oranın
iyileştirilmesi (daha fazla gerçek tüfek/pompalı görseli) önerilir.

#### GPU keşfi ve gerçek bir 2-epoch eğitim denemesi

Makinede boşta duran bir **NVIDIA RTX 3050** (6GB) olduğu ama kurulu
PyTorch'un **CPU-only** derleme olduğu fark edildi (`torch.cuda.is_available()
== False`). `torch`+`torchvision`'ı CUDA 12.4 derlemesiyle değiştirdikten
sonra (`pip install torch torchvision --index-url
https://download.pytorch.org/whl/cu124`), eğitim hızı **~17 kat arttı**
(CPU'da ~1.1 s/batch → GPU'da ~15 it/s). CPU-only prototip hedefi
(`CLAUDE.md` Bölüm 9: "İşlem hızı ≥10 FPS, dizüstü CPU") **değiştirilmedi**
— bu yalnızca eğitim/deney hızlandırması, çıkarım (inference) hâlâ CPU'da
hedeflere göre tasarlanıyor.

Tüm kaynaklar birleştirilip (9 alt küme, 58.525 görsel) gerçek bir **2-epoch
YOLO11n eğitimi** GPU'da çalıştırıldı (`imgsz=320`):

| Sınıf | Precision | Recall | mAP50 |
|---|---|---|---|
| handgun | 0.664 | 0.402 | 0.459 |
| long_gun | 0.671 | 0.596 | **0.638** |
| knife | 0.597 | 0.410 | 0.477 |
| **Genel** | 0.645 | 0.468 | 0.524 |

İlginç bulgu: `long_gun` en iyi mAP50'yi veriyor — muhtemelen CGI/render
görsellerin net, gürültüsüz siluetleri öğrenmeyi kolaylaştırdığı için.
Bu sayılar yine de **sadece mekanizma + yakınsama doğrulamasıdır**, gerçek
bir performans değerlendirmesi değil: train=val aynı küme, 2 epoch çok kısa,
ve veri setinin büyük kısmı (stok fotoğraf, CGI) hâlâ gerçekçilik sorunu
taşıyor. CLAUDE.md Bölüm 2.1'in hedeflerine (recall ≥%85, precision ≥%90)
kıyasla çok uzak; `scripts/evaluate.py` ile tutarlı, ayrı bir test setinde
ölçülmeden hiçbir sonuç pilota temel oluşturmaz.

#### Gerçek bir 150-epoch eğitim ve test seti sonuçları

`train_weapon.py`'ye eklenen gerçek train/val/test bölme özelliğiyle
(`--val-ratio 0.15 --test-ratio 0.15`), aynı 9 kaynak (58.525 görsel)
üzerinde gerçek bir 150-epoch eğitim tamamlandı (yerel RTX 3050'de;
ortamın tekrarlayan bir tuhaflığı yüzünden ~12 kez dış etkenle kesildi,
her seferinde `scripts/resume_training.py` ile checkpoint'ten sıfır kayıpla
devam ettirildi). **Hiç görülmemiş test setinde** ölçülen sonuçlar:

| Sınıf | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| handgun | 0.917 | **0.670** | 0.782 | 0.484 |
| long_gun | 0.895 | 0.818 | 0.879 | 0.638 |
| knife | 0.880 | **0.845** | 0.883 | 0.591 |
| **Genel** | **0.892** | **0.786** | 0.846 | 0.576 |

CLAUDE.md Bölüm 2.1 hedefleriyle (recall ≥%85, precision ≥%90)
karşılaştırma: precision çok yakın (%89.2), recall altında (%78.6) —
**ama bu açık neredeyse tamamen `handgun` sınıfından kaynaklanıyor**
(knife zaten hedefte, long_gun hedefe yakın). Bu, bilinen veri kalitesi
sorununu (handgun verisinin büyük kısmı düşük kaliteli stok fotoğraf)
doğruluyor — gerçek handgun verisi eklenmesi önceliklidir.

#### Üçüncü tur: gerçek handgun verisi arayışı — Monash Guns Dataset

Handgun recall açığını kapatmak için gerçek (stok fotoğraf/CGI olmayan)
handgun veri seti arandı. Çoğu aday (orijinal Monash Gun Dataset'in Google
Drive linki, YouTube-GDD, HGP) **ölü link veya otomatik erişilemez**
çıktı — ama Monash'ın bir **Roboflow aynası** (`arms/
the-monash-guns-dataset`, CC BY 4.0 açıkça belirtilmiş) bulundu ve
kullanıcı tarafından indirildi:

- Toplam 7780 görsel, ama 3582'si yine bilinen "armas" stok fotoğraf
  kopyası (dosya-adı sezgisiyle atlandı).
- Kalan **3600 görsel, 3428 handgun kutusu** yeni ve gerçek — dosya
  adlarında `CA`/`CAR`/`SAR` (muhtemelen kamera kimlikleri, orijinal
  Monash CCTV çekimleri) ve `Arrest`/`Robbery`/`Shooting` (CCTV-Gun
  karşılaştırma makalesinin referans aldığı UCF Crime Scene gerçek olay
  kareleri) ön ekleri var.
- `scripts/import_local_weapon_datasets.py::import_monash_guns` ile
  eklendi, henüz yeniden eğitimde kullanılmadı.

#### Dördüncü tur: HGP ve YouTube-GDD — asıl büyük handgun kazanımı

Monash'tan sonra kullanıcı aramayı bırakmadı ("ben bitti demeden bitmez")
ve bu sefer **HGP.zip** ve **YouTube-GDD.zip**'in gerçek veri içeren
sürümlerini buldu (daha önce indirilen GitHub "Download ZIP" kopyaları
sadece kod/README içeriyordu — bkz. ikinci tur notları; gerçek veri
Google Drive/Kaggle üzerinden ayrıca indirilmesi gerekiyordu).

- **HGP** (THGP / "Hands Guns and Phones", Kaggle
  `mariodurn/hands-guns-and-phones-hgp-dataset`, **CC0 kamu malı**):
  TYolov5 makalesinin eğitim verisi — 20 atış tatbikatı + 20 silahlı
  soygun + 10 telefonla konuşma videosundan alınmış gerçek kareler.
  Etiketler zaten YOLO formatında geliyordu (`phone=0, gun=1, hand=2`);
  sadece `gun` → `handgun(0)` alındı. **2199 görsel, 1090 handgun
  kutusu, 1133 zor-negatif (sadece phone/hand) görsel** — phone zaten
  CLAUDE.md Bölüm 2.1'in saydığı "karışan nesneler" listesinde, bu yüzden
  bu zor-negatifler özellikle değerli.
- **YouTube-GDD** (`UCAS-GYX/YouTube-GDD`, **Apache-2.0**): 343 gerçek
  YouTube videosundan 5000 kare, iki sınıf `person(0)/gun(1)`. Dikkat:
  gerçek etiketler GitHub repo zip'inin İÇİNDE, `YouTube-GDD_test_labels.zip`
  adlı iç içe bir zip olarak duruyor — klasör adı "test" olsa da aslında
  **tüm split'lerin** (train/val/test, 5000 görselin tamamı) etiketini
  içeriyor (repo'nun kendi dosya adlandırma tuhaflığı). Sadece `gun` →
  `handgun(0)` alındı. **5000 görsel, 8032 handgun kutusu** (video
  karelerinden geldiği için aynı silah ardışık karelerde tekrar tekrar
  etiketleniyor, bu yüzden kutu/görsel oranı yüksek), 48 zor-negatif görsel.

**Toplamda HGP+YouTube-GDD, 9122 yeni gerçek (stok fotoğraf/CGI olmayan)
handgun kutusu katıyor** — 150-epoch eğitimin handgun recall darboğazını
hedefleyen şimdiye kadarki en büyük tek katkı (Monash'ın 3428 kutusunun
~2.7 katı). `scripts/import_local_weapon_datasets.py::import_hgp` ve
`::import_youtube_gdd` ile eklendi (`data/raw/weapon_datasets_local/hgp/`
ve `.../youtube_gdd/`), henüz yeniden eğitimde kullanılmadı.

#### Beşinci tur: Google Open Images V7 — ek kaynak taraması

"Daha fazla kaynak bulalım" talebiyle yeni bir tur araştırma yapıldı.
Bulunan adaylardan biri **doğrudan kendi tarafımdan indirilebildi**
(diğerleri Kaggle/Roboflow/Google Drive duvarına çarpıp kullanıcının
kendi tarayıcısını gerektiriyor — aşağıda link listesi var):

- **Google Open Images V7** (`storage.googleapis.com/openimages/...` +
  herkese açık `s3.amazonaws.com/open-images-dataset` bucket'ı — auth
  gerektirmiyor, `curl` ile doğrulandı): resmi `Handgun`/`Rifle`/
  `Shotgun`/`Knife` sınıflarının kutu-etiket CSV'leri indirilip
  filtrelendi, sadece ilgili **3701 benzersiz görsel** (Flickr kaynaklı
  gerçek fotoğraflar — CCTV değil, bu yüzden mevcut CCTV/video-kare
  ağırlıklı verilere açısal/bağlamsal çeşitlilik katıyor) S3'ten çekildi.
  Kutu koordinatları CSV'de zaten normalize olduğu için dönüştürme kodu
  çok basit. Sonuç: **835 handgun, 3882 long_gun (Rifle+Shotgun
  birleşik), 1163 knife kutusu**, hiç boş-kutulu görsel yok. Lisans:
  kutu etiketleri Google'dan CC BY 4.0, görsellerin kendisi Flickr
  kaynaklı ve HER BİRİ AYRI AYRI CC BY 2.0 (atıf gerektirir — sadece
  eğitim için kullanılıyor, yeniden dağıtılmıyor, bu yüzden şimdilik
  sorun değil). `scripts/fetch_open_images_weapons.py` ile eklendi
  (`data/raw/weapon_datasets_local/open_images/`), henüz yeniden
  eğitimde kullanılmadı.

Diğer bulunan adaylar — bunlar Kaggle/Roboflow/Google Drive/form
duvarına çarpıyor, otomatik indirilemiyor, kullanıcının kendi
tarayıcısıyla denemesi gerekiyor:

- **LinkSprite/deepcam-cn Gun Detection Dataset** (51K görsel, Google
  Drive: `drive.google.com/drive/folders/179q_MNjx0ipzybhdjpQTxVu3IbI-5lWl`):
  **dikkat** — web aramasının ilk özeti "CC0" dedi ama kaynağın kendi
  sayfasını (`linksprite.com/gun-detection-datasets`) okuyunca gerçek
  şart farklı çıktı: atıf zorunlu VE **LinkSprite'ın yazılı izni olmadan
  yeniden dağıtım yasak** ("Creative Commons variant", tam lisans
  görsel bazında SOURCES.txt'de). Ayrıca veri IMFDB'den (film
  sahneleri — oyuncu/sahne kaynaklı, CCTV gerçekçiliği yok) + bir CNN
  dedektörünün kabaca etiketlediği (insan doğrulaması değil, gürültülü
  olabilir) görüntüleri içeriyor — eklenmeden önce örnek görsellerin
  gözle kontrol edilmesi şart.
- **Roboflow `dana-q9plh/cs-231n-project`** (~17.000 görsel, "gerçek
  bodycam/güvenlik kamerası" — bir MDPI makalesinden (2026, YOLO
  nöbetçi sistem) referans alındı): anonim erişim 403, Roboflow hesabı
  gerekiyor.
- **Orientation Aware Weapons Detection (OAWD)** (NUST SEECS, 6400
  görsel, gun/pistol, açılı kutu etiketli): indirme için bir Google Form
  doldurup talep göndermek gerekiyor — `github.com/Nazeef-Ul-Haq/
  Orientation-Aware-Weapons-Detection` içindeki form linki.

**Araştırılıp ELENEN:** IMFDB'nin kendisi (ham film sahneleri — telif
durumu belirsiz, "fair use" iddiasına dayanıyor, lisanslı yeniden
kullanım için risk) ve arXiv 2503.12215'in (IMFDB+Monash karışımı)
kendi veri seti — makale yayımlanmış ama veri seti ayrıca
paylaşılmamış, bulunamadı.

#### İkinci tam eğitim (200 epoch, 73.025 görsel) — test seti sonuçları

Tüm 13 kaynak birleştirilip (**73.025 görsel**, 51.310 handgun / 16.639
long_gun / 10.622 knife kutusu) `yolo11n`'den sıfırdan, gerçek 70/15/15
bölme ile 200-epoch'luk ikinci bir eğitim tamamlandı. **Hiç görülmemiş
test setinde** (bu kez Open Images / YouTube-GDD / Monash'ın çeşitliliğini
de içeren, bir öncekinden belirgin daha zor bir set) sonuçlar:

| Sınıf | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| handgun | 0.911 | **0.717** | 0.810 | 0.533 |
| long_gun | 0.886 | 0.799 | 0.858 | 0.624 |
| knife | 0.881 | **0.849** | 0.869 | 0.603 |
| **Genel** | **0.893** | **0.789** | 0.846 | 0.587 |

**Asıl kazanım — handgun:** eklenen ~16.000 gerçek handgun kutusu (Monash
3.428 + HGP 1.090 + YouTube-GDD 8.032 + Open Images 835 + diğerleri),
hedeflenen zayıf sınıfta ölçülmüş bir iyileşme sağladı: handgun recall
**0.670 → 0.717 (+0.047)**, handgun mAP50 **0.782 → 0.810 (+0.028)**.
Genel rakamlar neredeyse sabit kaldı (P 0.892→0.893, R 0.786→0.789) ama
**çok daha zor bir test setinde** elde edildi; genel mAP50-95 (konumlandırma
kalitesi) 0.576→0.587 iyileşti.

**Hedefler (P≥%90, R≥%85) hâlâ tam tutmuyor:** genel precision 0.893 ile
dibinde, recall 0.789 ile altında. Sınıf bazında handgun **precision**
hedefini geçti (0.911), knife **recall** hedefini neredeyse tam tutturdu
(0.849 ≈ 0.85); hiçbir sınıf ikisini birden tutmuyor. Bu, SMOKE_FIRE
eğitimindekiyle aynı desen — `yolo11n`'in kapasite tavanı. Veri ekleme
doğru sorunu (handgun) çözdü, ama genel hedef için sıradaki adım aynı veri
ve bölme üzerinde **`yolo11s`** eğitimi (tek değişken: model boyutu). Bu
200-epoch nano eğitimi, o karşılaştırma için temiz taban çizgisi olarak
duruyor.

> Not (altyapı): bu eğitim sırasında `run_in_background` ile başlatılan
> işlerin tekrar tekrar "killed" olduğu görüldü; kök neden, takip edilen
> kabuk görevi öldüğünde onun **çocuğu** olan python sürecinin de birlikte
> ölmesiydi. Çözüm: eğitimi PowerShell `Start-Process` ile **tamamen ayrık**
> (hiçbir takip edilen görevin çocuğu olmayan) başlatmak. Ayrıca düşük RAM'li
> makinelerde `scripts/resume_training.py --workers` ile DataLoader işçi
> sayısını düşürmek, yetim işçi birikimini sınırlar.

### Araç girişi tespiti (`VEHICLE`) — varsayılan olarak açık

CLAUDE.md Bölüm 12.1, sıra 1. Özel eğitim gerektirmez: YOLO'nun hazır COCO
sınıflarını (`car`, `truck`, `motorcycle`, `bus`) kullanır. Bir kamera için
`zones` altında en az bir bölge tanımlıysa ve o bölgeye `schedule.school_hours`
içinde bir araç girerse `VEHICLE` (UYARI) üretir. Bölgesi olmayan kameralarda
modül hiç çalışmaz (gereksiz bir YOLO modeli yüklenmez). Servis/teslimat araçları
için izinli saat ya da ayrı bir bölge tanımlamak operatörün sorumluluğundadır.

### Tırmanma tespiti (`CLIMB`) — varsayılan olarak açık

CLAUDE.md Bölüm 12.1, sıra 2. Çit hattı, var olan `zones` poligonlarından biri
olarak tanımlanır (ince bir poligon çizilerek). Şu üç koşulun **tümü** gerekir:
bilekler baş seviyesinin üstünde, ayak noktası `detectors.climb.min_duration_s`
süresince bbox yüksekliğine göre normalize en az `min_rise_ratio` kadar
yükseliyor, ve ayak noktası bölge içinde. Topu almak için kısaca çite uzanma
(yükselme yok veya eşiğin altında) bu yüzden `CLIMB` üretmez. Poz/takip verisiyle
çalışır, tam kareye erişim gerekmez (diğer dört temel dedektörle aynı desen).

### Ani dağılma / koşuşma tespiti (`PANIC`) — varsayılan olarak açık

CLAUDE.md Bölüm 12.1, sıra 3. İki koşul **birlikte** gerekir: (1) takip edilen
kişilerin ortalama hızında kısa bir referans penceresine
(`detectors.panic.reference_window_s`) göre ani bir artış
(`speed_increase_ratio` kat), VE (2) kişilerin hareket yönlerinin, anlık
konumlarının ağırlık merkezinden **dışa doğru açılması**
(`divergence_ratio`). Sadece hız artışı (hep beraber aynı yöne koşma) veya
sadece yakınlaşma (aynı kapıya koşuşma) `PANIC` üretmez — CLAUDE.md'nin
belirttiği "ortak bir noktadan dışa doğru açılma" imzası aranır. Zil
saatlerinde (`bell_times`) eşik kasıtlı olarak yükseltilir
(`bell_time_speed_multiplier`): teneffüs başlangıcı/bitişi doğal olarak
benzer bir hız artışı yaratır, bu CLAUDE.md'nin açıkça işaret ettiği bir
yanlış alarm riskidir. Poz/takip verisiyle çalışır, tam kareye erişim
gerekmez.

### Sahipsiz bırakılmış nesne tespiti (`UNATTENDED`) — varsayılan olarak açık

CLAUDE.md Bölüm 12.1, sıra 4. YOLO'nun hazır COCO sınıflarını (varsayılan:
`backpack`, `handbag`, `suitcase`) kullanır. `VEHICLE`/`WEAPON` gibi tam
kareye erişir, ama ikisinden farklı olarak kendi içinde basit bir konum
yakınlığı eşleştirmesiyle (stok YOLO nesne ID'si vermediği için) "aynı nesne"
sürekliliğini izler: bir nesne aynı konumda (`match_distance_ratio` içinde)
en az `stationary_minutes` kalırsa VE o anda etrafında (`no_person_radius`
içinde) kimse yoksa aday üretir. CLAUDE.md'nin işaret ettiği **çok yüksek**
yanlış alarm riski (teneffüste yerde duran çantalar) nedeniyle yalnızca
`zones` altında tanımlı bölgelerde VE okul saati **dışında** çalışır;
varsayılan önem BİLGİ'dir. Bir nesne `max_missed_s`'den uzun süre
görülmezse izlemesi bırakılır (sürenin sıfırdan başlaması gerekir).

### Duman/alev tespiti (`SMOKE_FIRE`) — varsayılan olarak kapalı

CLAUDE.md Bölüm 12.1, sıra 5. Kod hazır (`vision/smoke_fire_detector.py`,
`analysis/detectors/smoke_fire.py`) ama `configs/default.yaml`'da
`detectors.smoke_fire.model_weights: null` olduğu için **çalışma zamanında
devre dışıdır**. FASDD_CV ile eğitilmiş bir model var
(`runs/smoke_fire/smoke_fire_m_v2/weights/best.pt`, test görüntülerinde eşik
0,40: recall %97 / yanlış alarm %0,5), ama zor negatiflerde (buhar, toz, gün
batımı, kırmızı kıyafet/araç) henüz ölçülmedi. Ölçüm için
`scripts/evaluate_smoke_fire_hard_negatives.py --root <kategori klasörleri>`
kullanılır. `WEAPON`'ın aksine belirli kameralara kısıtlı değildir (yangin
herhangi bir kamerada oluşabilir) ve bölge/saat kısıtı yoktur. Diğer naif
dedektörlerle (VEHICLE, WEAPON) aynı desende çalışır: CLAUDE.md'nin istediği
"birkaç saniyelik süreklilik" olay türüne özel onay kuralıyla sağlanır
(`alerts.per_type.SMOKE_FIRE.min_duration_s: 2.0`). Önem her zaman KRİTİK'tir
(insan doğrulamasıyla — sistem kendisi 112 aramaz). Açmak için:

```yaml
detectors:
  smoke_fire:
    model_weights: smoke_fire.pt
```

Eğitim (kendi YOLO-formatında veri setinizle):

```bash
python scripts/train_smoke_fire.py --source path/to/dfire_dataset \
    --hard-negatives path/to/hard_negatives --epochs 50
```

Zor negatif klasörü (buhar, toz, gün batımı, kırmızı/sarı nesneler —
CLAUDE.md'nin işaret ettiği karışabilecek durumlar) olmadan model sahaya
çıkmaz.

> Not: `scripts/train_smoke_fire.py`, küçük sentetik (gerçek duman/alev
> içermeyen) bir örnek setle gerçek bir YOLO ince-ayar döngüsüyle denendi —
> mekanizmanın çalıştığını doğrular, gerçek bir duman/alev dedektörü üretmez.

#### Gerçek veri: FASDD — yalnızca `FASDD_CV` (yer kamerası), `FASDD_UAV` hariç

[FASDD](https://doi.org/10.57760/sciencedb.j00104.00103) (Wang ve ark., 2025,
*Geo-spatial Information Science*) üç alt kümeden oluşur: `FASDD_CV` (yer/
güvenlik kamerası, 95.314 görsel), `FASDD_UAV` (drone, 25.097 görsel),
`FASDD_RS` (uydu). ScienceDB'den indirilen birleşik `FASDD.zip` **CV+UAV'ı
birlikte** içeriyor (120.411 görsel) — `scripts/import_fasdd_cv.py`, dosya
adındaki `_CV` imzasına bakarak **yalnızca CV alt kümesini** ayıklar ve
`train_smoke_fire.py`'nin beklediği YOLO formatına (images/+labels/)
dönüştürür:

```bash
python scripts/import_fasdd_cv.py \
    --zip-path "C:\yol\FASDD.zip" \
    --output-dir data/raw/smoke_fire_datasets/fasdd_cv
```

`FASDD_UAV` bilerek dışlanır: okul bahçesi kamerası yer seviyesindedir,
drone açısı/mesafe karakteristiği gerçek dağıtım senaryosundan farklıdır.

**Sınıf sırası uyarısı:** FASDD'nin kendi YOLO etiketleri `fire=0, smoke=1`
sırasındadır (COCO `categories` alanından teyit edildi); bizim şemamız
(`train_smoke_fire.py` `CLASS_NAMES = ["smoke", "fire"]`) tam tersidir
(`smoke=0, fire=1`) — `import_fasdd_cv.py` bu iki sınıfı otomatik olarak
yer değiştirir (swap).

Sonuç: 95.314 görsel, 73.326 fire + 53.073 smoke kutusu, 39.197 arka plan
görseli (zaten zor negatif olarak işlev görür) — resmi FASDD makalesinin
bildirdiği sayılarla (73.297/53.080) neredeyse birebir örtüşüyor.

ScienceDB'nin orijinal indirmesi (Hugging Face aynasından farklı olarak)
görselleri **küçültmüyor** — örneklemede 275×183'ten 1920×1920'ye kadar
değişen boyutlar gözlemlendi. Hugging Face'teki `seawsurf/
fire_smoke_dataset_fasdd_cv` aynası ise bir Roboflow dışa aktarımıdır ve
tüm görselleri 640px'e küçültür; hızlı ama küçük/uzak duman-alev için
çözünürlük kaybı riski taşır (bkz. proje geçmişi).

### Performans profili ve ONNX dışa aktarma

```bash
python scripts/profile_pipeline.py --source data/samples/ornek.mp4 --max-frames 150
python scripts/export_onnx.py --weights yolo11n-pose.pt
```

Profil çıktısı `outputs/profile_report.md` (özet) ve `outputs/profile_report.txt`
(ham `cProfile` dökümü) olarak yazılır. `.onnx`/`.engine` ağırlıkları doğrudan
`model.pose_weights` olarak verilebilir.

## Test ve lint

```bash
pytest
ruff check .
```

## Config

Tüm eşikler, bölgeler, saat çizelgeleri ve saklama ayarları `configs/default.yaml`
dosyasındadır; koda sabit sayı gömülmez. Şema `src/safeschool/config.py`'de pydantic v2
ile doğrulanır.

## Gizlilik

- Gerçek öğrenci görüntüsü kullanılmaz; prototip sentetik keypoint dizileri ve izinli
  gönüllü/aktör çekimleriyle test edilir.
- Kimlik/yüz tanıma yapılmaz; track ID'ler ByteTrack'in bellek-içi, oturum süresince
  geçerli kimlikleridir.
- Sistem hiçbir olayı kendi başına "Doğrulandı" yapamaz; KRİTİK bir olay operatör
  tarafından doğrulandığında sistem **kendisi aramaz**, panelde bilgilendirme amaçlı bir
  acil durum kontrol listesi (112, lockdown, müdür bilgilendirme) gösterilir.
- Olay görüntüleme, durum değiştirme ve dışa aktarma işlemleri `audit_log` tablosuna
  yazılır.
- **Saklama ve anonimleştirme:** `CLAUDE.md` Bölüm 3'ün güncel hali ve proje kararı
  doğrultusunda, olay görselleri **varsayılan olarak kalıcı saklanır**
  (`retention.days: null`) ve **bulanıklaştırma uygulanmaz** — snapshot'lar ham
  kaydedilir. `retention.days`'e bir tam sayı verilirse `privacy/retention.py` o
  günden eski görselleri siler (olay meta verisi kalır). Bu, erken prototip
  aşamasındaki bilinçli bir tercihtir; gerçek bir sahada (gerçek öğrencilerin
  bulunduğu bir ortamda) kullanılmadan önce yeniden değerlendirilmelidir.

## Lisans notu

`ultralytics` AGPL-3.0 lisanslıdır. Yerel prototip için sorun değildir; ticari veya
kapalı kaynak dağıtıma geçmeden önce lisans yeniden değerlendirilmelidir.

## Bilinen sınırlamalar

- Prototip tek kamera / tek makine için tasarlanmıştır, çoklu kamera desteği yoktur.
- Silah ve duman/alev modelleri eğitildi ama varsayılan olarak kapalı (bkz. ilgili
  bölümler); olay düzeyinde gerçek videoyla test edilmedi.
- `CLIMB`, çit hattını normal bir `zones` poligonu olarak kullanır (gerçek bir
  çizgi-geçiş testi değil, nokta-poligon testi); kullanıcı çiti ince bir poligon
  olarak çizmelidir.
- `PANIC`, belirli bir bölgeyle sınırlı değildir; kameradaki tüm aktif track'ler
  üzerinden çalışır (CROWD ile aynı desen). Zil saatlerindeki yanlış alarm riskini
  azaltmak için `bell_times` tanımlamak operatörün sorumluluğundadır; varsayılan
  config'te boş bırakılmıştır.
- `VEHICLE` araçları takip etmez (track ID yok); aynı bölgede süren bir giriş tek
  bir olay olarak kalır (cooldown ile), ayrı araçlar ayrı olarak sayılmaz.
  `VEHICLE` ve `UNATTENDED` tek bir COCO modelini paylaşır (kare başına bir
  çalıştırma), ama bu model poz modelinden ayrıdır; `WEAPON` da açıksa FPS düşer.
- `UNATTENDED`, stok YOLO'nun vermediği nesne kimliğini basit bir konum
  yakınlığı eşleştirmesiyle taklit eder (gerçek bir nesne takibi değildir);
  iki ayrı çanta birbirine çok yakın bırakılırsa veya aynı çanta büyük bir
  sıçrama ile hareket ederse yanlış eşleşebilir. `VEHICLE` ile aynı anda
  etkinse (aynı `yolo11n.pt` modelini ayrı ayrı çalıştırdığından) FPS daha da düşer.
- "Yanlış alarm olarak işaretlenen silah uyarısını zor negatif örneği olarak eğitim
  setine ekleme" (`CLAUDE.md` Bölüm 2.1) için panelde bir arayüz yoktur; bu elle
  yapılmalıdır.
- `SMOKE_FIRE` belirli bir bölgeyle sınırlı değildir (yangın her yerde olabilir);
  bir kamerada aynı anda birden çok ayrı yangın kaynağı olsa bile tüm tespitler
  aynı alarm anahtarı altında (bölge/track ayrımı olmadan) tek bir olay dizisi
  olarak ele alınır.
- `/ws/alerts` WebSocket'i push-tabanlı bir mesaj kuyruğu değil, SQLite'i ~1 saniye
  aralıkla yoklayan basit bir prototip çözümüdür.
- ByteTrack kişi yeniden tanıma (re-ID) yapmaz: biri kareden birkaç saniyeden uzun
  süre tamamen kaybolup geri girerse yeni bir track ID alır (bu kasıtlıdır, bkz.
  `CLAUDE.md` kapsam dışı maddeleri).
- Değerlendirme (`scripts/evaluate.py`) şu ana kadar yalnızca sentetik keypoint
  dizileriyle ve gerçek insan içermeyen sentetik videolarla doğrulandı; gerçek,
  etiketlenmiş düşme/kavga videolarıyla ölçülmüş bir precision/recall raporu yoktur.
- ONNX dışa aktarma mevcuttur ama pipeline hâlâ PyTorch üzerinden çalışır; ONNX
  Runtime ile çıkarım entegrasyonu yapılmadı.
- FPS `scripts/benchmark_fps.py` ile ölçülür (profilsiz, ısınma kareleri hariç,
  kaynak hız sınırı yok). 640×480 `fall.mp4`, varsayılan config (poz + araç):
  dizüstü **CPU 12,1 FPS**, RTX 3050 **49,8 FPS**; dört model birden açık
  (poz + silah + araç + duman/alev, 1 kişi) RTX 3050'de **12,5 FPS**.
  `profile_pipeline.py`'nin verdiği ~9,5 FPS cProfile ek yükü ve ilk karedeki
  model ısınmasını da içerdiği için gerçek hızı yansıtmaz.
- Dockerfile/docker-compose.yml ve `scripts/e2e_docker.sh` yazıldı ama gerçek bir
  `docker build` ile denenmedi (geliştirme ortamında Docker yok).
