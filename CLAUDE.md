# SAFE SCHOOL AI — Master Proje Açıklaması

> Bu dosya projenin tek doğruluk kaynağıdır. Kod yazmadan önce baştan sona oku.
> Buradaki kurallarla çelişen bir şey yapman gerekirse önce sor.

## 1. Proje Özeti

SAFE SCHOOL AI, okul bahçesindeki kamera görüntülerini gerçek zamanlı analiz ederek
olağan dışı güvenlik olaylarını erken tespit eden ve yetkili personeli bilgilendiren,
**gizlilik odaklı** bir erken uyarı sistemidir.

Sistem bir **karar destek aracıdır**, karar verici değildir. Ürettiği her uyarı bir
"olası olay" bildirimidir; kesin tespit değildir ve insan doğrulamasından geçer.

**Şu anki aşama:** Yalnızca okul bahçesi için, yerel bilgisayarda (CPU veya tek GPU)
çalışan bir **prototip**. Gerçek öğrenci görüntüsü kullanılmayacak.

## 2. Prototip Kapsamı — Tespit Edilecek Olaylar

| Kod | Olay | Temel sinyal | Varsayılan önem |
|---|---|---|---|
| `INTRUSION` | Yasak bölgeye / mesai dışı giriş | Kişinin ayak noktası tanımlı poligonun içinde + saat çizelgesi | UYARI |
| `FALL` | Düşme | Gövde açısı, bbox en/boy oranı, kalça noktasının ani düşüşü | UYARI |
| `IMMOBILE` | Düştükten sonra yerde hareketsiz kalma | `FALL` sonrası N saniye düşük keypoint hareketi | KRİTİK |
| `FIGHT` | Kavga / itişme | Yakın mesafedeki 2+ kişi, yüksek bilek/kol hızı, zaman içinde süreklilik | UYARI (uzun sürerse KRİTİK) |
| `CROWD` | Ani kalabalık toplanması | Bir bölgede kısa sürede kişi sayısının eşik üstüne çıkması | BİLGİ / UYARI |

Önem seviyeleri: `BILGI` < `UYARI` < `KRITIK`.

### Kapsam dışı (prototipte bilerek yapılmayacak)
- Yüz tanıma, biyometrik kimlik, kişi yeniden tanıma (re-ID) ve kıyafet/özellik eşleştirme
- Silah tespiti **ilk prototipte yoktur**. Temel sistem çalıştıktan sonra ayrı bir modül
  olarak eklenecektir (bkz. Bölüm 2.1).
- Ses kaydı ve ses analizi
- Otomatik 112 araması veya herhangi bir otomatik dış bildirim
- Bireysel öğrenci davranış profili, puanlama ve geçmiş takibi

## 2.1 Silah Tespiti Modülü (`WEAPON`) — Öncelikli Ek Modül

Silah ve kesici alet tespiti projenin öncelikli hedeflerinden biridir. Bu yüzden temel
prototipten (Faz 0–9) hemen sonra, kendi fazında (Faz 10) ele alınır. Temel sistemden
sonraya bırakılmasının nedeni, alarm yönetimi, gizlilik katmanı ve değerlendirme
altyapısının önce hazır olması gerektiğidir. Bunlar olmadan silah alarmının güvenilirliği ölçülemez.

### Neden zor
- **Nesne çok küçük.** Geniş açılı bir bahçe kamerasında tabanca veya bıçak 10–30 pikselde kalır.
  Tüm kareye bakan bir model bunu güvenilir şekilde göremez.
- **Karışan nesneler çok.** Telefon, şemsiye, sopa, oyuncak silah, cetvel, matara, uzaktan kumanda.
- **Yanlış alarmın bedeli yüksek.** Gereksiz panik yaratır ve personelin sisteme güvenini kaybettirir.
  Kaçırılan alarmın bedeli ise daha da yüksektir. Bu nedenle eşik ayarı dikkatle ölçülmelidir.

### Yaklaşım: iki aşamalı, ele odaklı tespit
1. YOLO-Pose kişiyi ve bilek keypoint'lerini zaten buluyor.
2. Her bileğin çevresinden, **tam çözünürlüklü kareden** yüksek çözünürlüklü bir kırpıntı alınır
   (bilek çevresi, kişi boyuna göre normalize).
3. Bu kırpıntılarda silah/bıçak için eğitilmiş özel bir dedektör çalışır
   (`handgun`, `long_gun`, `knife` sınıfları).
4. Destekleyici sinyal: kolun öne uzatılıp sabit tutulması gibi duruş bilgisi skoru artırabilir,
   ancak tek başına alarm üretmez.
5. Zamansal doğrulama: aynı track'te en az `k` karede, art arda tespit gerekir.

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
sağlandı. Olay düzeyindeki hedefler (yukarıdaki tablo) gerçek videoda
ölçülene kadar modül `detectors.weapon.model_weights: null` (kapalı) kalır.

### Kamera konumu
Bahçe kamerası tek başına yetersiz kalabilir. Silah tespiti için en verimli yer, kişilerin kameraya
yakın geçtiği **giriş kapıları ve turnikelerdir**. Modül, kamera bazında açılıp kapatılabilmelidir
(`detectors.weapon.enabled_cameras`).

### Alarm kuralları
- Önem her zaman `KRITIK`'tir ve uyarı **anında** yetkili güvenlik personeline gider.
- Uyarı, operatörün birkaç saniyede karar verebilmesi için şunları gösterir: kırpılmış el bölgesi
  görüntüsü (yalnızca el çevresi, baş bulanık), tam kare (baş bulanık) ve güven skoru.
- 112 yine **otomatik aranmaz**. Operatör `DOGRULANDI` dediğinde acil durum kontrol listesi
  (112, kilitlenme/lockdown prosedürü, okul müdürü) ekranda açılır.
- `YANLIS_ALARM` olarak işaretlenen silah uyarılarının görüntüsü, kullanıcı onayıyla
  "zor negatif" örnek olarak eğitim setine eklenebilir. Bu görüntüler de anonimleştirilmiş olmalıdır.

### Veri
- Açık veri setleri: Granada Üniversitesi tabanca veri seti (Olmos ve ark.), kesici alet ve
  küçük nesne veri setleri (ör. Sohas) ve uygun lisanslı Roboflow setleri.
  **Her birinin lisansı kullanmadan önce kontrol edilir.**
- Kendi çekimler: kapalı alanda, yetişkin gözetiminde, okul yönetiminin bilgisi dahilinde,
  açıkça oyuncak veya replika nesnelerle yapılır. Kamu alanında bu tür çekim yapılmaz.
- **Zor negatifler zorunlu:** telefon, şemsiye, sopa, matara, kalem kutusu, oyuncak tabancayı
  elinde tutan kişiler. Model bunlarla da test edilmeden sahaya çıkmaz.

### Hedefler (başlangıç)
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

Bu kurallar kodda zorunlu olarak uygulanır ve testlerle korunur:
  
    
4. **Saklama süresi.** Olay görselleri varsayılan olarak proje bellğine kaydedilir  
   (config: `retention.days`). Olay meta verisi (zaman, tür, skor, durum) ile birlikte.
5. **Erişim kaydı.** Olay görüntüleme, durum değiştirme ve dışa aktarma işlemleri
   `audit_log` tablosuna yazılır (kim, ne zaman, ne yaptı).
6. **İnsan doğrulaması.** Sistem hiçbir olayı kendi başına "doğrulandı" durumuna getiremez.
   112 / acil durum prosedürü yalnızca operatör olayı `DOGRULANDI` yaptıktan sonra
   arayüzde **bir kontrol listesi olarak** gösterilir; sistem arama yapmaz.
7. **Dil.** Arayüz ve uyarı metinlerinde "suç", "saldırgan", "şüpheli kişi" gibi
   suçlayıcı ifadeler kullanılmaz. Örnek: "Olası düşme tespit edildi — kontrol ediniz".

## 4. Mimari

```
[Video Kaynağı] → [Tespit + Poz] → [Takip] → [Track Buffer] → [Olay Dedektörleri]
  webcam/dosya/RTSP   YOLO-Pose      ByteTrack   zaman pencereleri   kural tabanlı
                                                                     │
                                                                     ▼
[Streamlit Paneli] ← [FastAPI] ← [SQLite] ← [Gizlilik Katmanı] ← [Alarm Yöneticisi]
  canlı görüntü,       REST +       olaylar,    anonimleştirme,      doğrulama penceresi,
  olay listesi,        WebSocket    audit log   saklama süresi       cooldown, önem,
  doğrulama                                                          durum makinesi
```

### Modüllerin sorumlulukları
- **ingest:** Webcam, video dosyası veya RTSP'den kare okur. Ayrı thread'de çalışır, FPS
  sınırlar, bağlantı koptuğunda yeniden bağlanır. Her kareye zaman damgası ekler.
- **vision:** Ultralytics YOLO-Pose (`yolo11n-pose` varsayılan) ile kişi bbox'ı ve 17
  COCO keypoint'ini çıkarır. ByteTrack ile track ID atar.
- **analysis:** Her track için son N saniyelik keypoint/bbox geçmişini (`TrackBuffer`)
  tutar. Her olay türü için ayrı bir dedektör sınıfı vardır (`BaseDetector` arayüzü).
  Dedektörler yalnızca keypoint/bbox dizileri üzerinde çalışır, kareye (piksellere) erişmez.
  Bu sayede video olmadan, sentetik verilerle test edilebilirler.
- **alerts:** Dedektörlerden gelen aday olayları alır. Zamansal doğrulama (son `n`
  pencerenin en az `k` tanesinde tekrar), aynı olay için cooldown, önem ataması ve
  olay durum makinesini yönetir.
- **privacy:** Baş bölgesi bulanıklaştırma, saklama süresi temizliği, audit log yardımcıları.
- **storage:** SQLite + SQLAlchemy. Repository katmanı dışındaki kod doğrudan SQL yazmaz.
- **api:** FastAPI. Olay listeleme, detay, durum güncelleme, sağlık kontrolü ve canlı
  uyarılar için WebSocket. Basit API anahtarı ile yetkilendirme.
- **dashboard:** Streamlit. Canlı önizleme, olay listesi, doğrulama butonları, metrikler,
  bölge (poligon) yapılandırması.
- **evaluation:** Etiketli videolara karşı olay bazında precision/recall, saatlik yanlış
  alarm ve gecikme hesaplar.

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
- Paket yönetimi: `pyproject.toml` (+ `requirements.txt` üretilebilir)

> Not: Ultralytics AGPL-3.0 lisanslıdır. Prototip için sorun değildir; ticari veya kapalı
> kaynak dağıtıma geçmeden önce lisans yeniden değerlendirilmelidir. README'de belirt.

## 6. Dizin Yapısı

```
safe-school-ai/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── .gitignore                 # data/, outputs/, *.db, model ağırlıkları
├── configs/
│   └── default.yaml           # kaynaklar, bölgeler, eşikler, saat çizelgesi, saklama
├── src/safeschool/
│   ├── __init__.py
│   ├── __main__.py            # CLI giriş noktası
│   ├── config.py              # pydantic ile config şeması + yükleme
│   ├── logging_setup.py
│   ├── pipeline.py            # tüm modülleri birbirine bağlayan orkestratör
│   ├── ingest/video_source.py
│   ├── vision/
│   │   ├── pose_detector.py
│   │   └── tracker.py
│   ├── analysis/
│   │   ├── track_buffer.py
│   │   ├── geometry.py        # açı, mesafe, hız, poligon içinde mi vb.
│   │   └── detectors/
│   │       ├── base.py
│   │       ├── intrusion.py
│   │       ├── fall.py
│   │       ├── fight.py
│   │       └── crowd.py
│   ├── alerts/
│   │   ├── models.py          # EventCandidate, Event, Severity, EventStatus
│   │   └── manager.py
│   ├── privacy/
│   │   ├── anonymize.py
│   │   └── retention.py
│   ├── storage/
│   │   ├── db.py
│   │   └── repository.py
│   └── api/
│       ├── main.py
│       ├── schemas.py
│       └── routes/
├── dashboard/app.py
├── scripts/
│   ├── run_pipeline.py
│   ├── evaluate.py
│   └── make_synthetic.py      # sentetik keypoint dizileri üretir
├── tests/
│   ├── unit/
│   └── integration/
└── data/                      # git'e girmez
    ├── samples/
    └── labels/                # değerlendirme etiketleri (CSV)
```

## 7. Veri Modeli (SQLite)

- `events`: id, camera_id, type, severity, status, score, started_at, ended_at,
  created_at, zone_name , track_ids (JSON), snapshot_path ,
  details (JSON: tetikleyen ölçümler)
- `audit_log`: id, user, action, event_id (nullable), timestamp, meta (JSON)
- `users`: id, username, role (`operator` | `admin`), api_key_hash

Hiçbir tabloda yüz, kimlik, öğrenci adı veya kalıcı kişi tanımlayıcısı bulunmaz.

## 8. Konfigürasyon

Tüm eşikler, süreler, bölgeler ve saat çizelgeleri `configs/default.yaml` dosyasındadır.
Koda sabit sayı (magic number) gömülmez. Örnek alanlar:

```yaml
sources:
  - id: bahce_1
    uri: 0                 # webcam index, dosya yolu veya rtsp://...
    max_fps: 15
model:
  pose_weights: yolo11n-pose.pt
  conf: 0.4
  device: auto
zones:
  - name: cati_merdiveni
    camera_id: bahce_1
    polygon: [[0.1,0.2],[0.3,0.2],[0.3,0.5],[0.1,0.5]]   # normalize koordinatlar
    active_hours: "always"
schedule:
  school_hours: {weekdays: "08:00-17:00"}
detectors:
  fall:  {torso_angle_deg: 60, aspect_ratio: 1.0, hip_drop_speed: 1.2, immobile_seconds: 10}
  fight: {proximity: 0.8, wrist_speed: 2.5, min_duration_s: 1.5, window_s: 3.0}
  crowd: {min_people: 8, radius: 1.5, rise_window_s: 10}
  intrusion: {min_dwell_s: 2.0}
alerts:
  confirm_k: 3
  confirm_n: 5
  cooldown_s: 30
  timeout_min: 15
privacy:
  blur_strength: 35
  save_clips: false
retention:
  days: 7
```

Mesafe ve hız eşikleri **piksel değil, kişinin bbox yüksekliğine göre normalize** edilir.
Böylece kameraya uzak ve yakın kişiler için aynı eşik çalışır.

## 9. Başarı Kriterleri (Prototip Hedefleri)

| Metrik | Hedef |
|---|---|
| FALL recall / precision | ≥ %85 / ≥ %80 |
| FIGHT recall / precision | ≥ %75 / ≥ %70 |
| INTRUSION recall | ≥ %95 |
| Yanlış alarm (UYARI ve üstü) | ≤ 1 / kamera-saat |
| Olay başlangıcından uyarıya gecikme | ≤ 5 sn |
| İşlem hızı (dizüstü CPU, nano model) | ≥ 10 FPS |

Bunlar başlangıç hedefleridir. `scripts/evaluate.py` her çalıştırmada bu tabloyu üretir.

## 10. Veri Politikası

- Prototipte gerçek öğrenci görüntüsü **kullanılmaz**.
- Kullanılacak kaynaklar: izinli gönüllü/aktör çekimleri, lisansı uygun açık veri setleri
  (düşme: UR Fall, Le2i; şiddet: RWF-2000; lisanslar kullanmadan önce kontrol edilir),
  ve `make_synthetic.py` ile üretilen sentetik keypoint dizileri.
- `data/` klasörü git'e girmez.

## 11. Kodlama Kuralları

- Kod, değişken ve fonksiyon adları İngilizce; arayüz metinleri ve uyarılar Türkçe.
  Yorum ve docstring Türkçe veya İngilizce olabilir, ancak dosya içinde tutarlı olmalı.
- Tip ipuçları zorunlu; `ruff` temiz olmalı.
- Her dedektörün sentetik veriyle hem pozitif hem negatif birim testi olmalı.
- Gizlilik kuralları (madde 3) için ayrı testler olmalı. 
- Dış servis çağrısı yok; sistem tamamen yerel ve internetsiz çalışabilmeli
  (model ağırlıkları önceden indirildikten sonra).

## 12. Gelecek Aşamalar (yapılması planlanlar)

### 12.1 Planlanan ek olaylar (önerilen öncelik sırasıyla)

Prototip (Faz 0–9) tamamlanıp değerlendirme hedefleri tutturulmadan bu olaylara başlanmaz.
Hepsi mevcut `BaseDetector` arayüzü ve alarm yöneticisiyle çalışacak şekilde tasarlanmalıdır.

| Sıra | Kod | Olay | Nasıl tespit edilir | Zorluk | Yanlış alarm riski | Varsayılan önem |
|---|---|---|---|---|---|---|
| 1 | `VEHICLE` | Okul saatinde bahçeye araç girişi | YOLO'nun hazır COCO sınıfları (car, truck, motorcycle, bus) + poligon + saat çizelgesi | Kolay | Düşük. Servis ve teslimat araçları için izinli saat/bölge tanımı gerekir. | UYARI |
| 2 | `CLIMB` | Duvar veya çitten tırmanma | Çit hattı bir çizgi/ince poligon olarak tanımlanır. Bilekler başın üstünde, ayak noktası yükseliyor ve kişi hattı geçiyor ya da hattın üstünde. | Orta | Orta. Topu almak için çite uzanma karışabilir. Süre ve yükseklik eşiğiyle ayrılır. | UYARI |
| 3 | `PANIC` | Ani dağılma / koşuşma | Bölgedeki tüm track'lerin ortalama hızında ani artış ve hareket yönlerinin ortak bir noktadan dışa doğru açılması | Orta | Yüksek. Teneffüs zili ve oyunlar benzer görünür. Zil saatleri config'de tanımlanıp bu anlarda eşik yükseltilir. | UYARI |
| 4 | `UNATTENDED` | Sahipsiz bırakılmış nesne | COCO sınıfları (backpack, handbag, suitcase). Nesne T dakika sabit kalır ve yarıçap içinde kimse yoktur. | Orta–Zor | Çok yüksek. Teneffüste öğrenci çantaları sürekli yerde durur. Yalnızca seçilmiş bölgelerde ve okul saati dışında etkinleştirilmeli. | BILGI |
| 5 | `SMOKE_FIRE` | Duman veya alev belirtisi | Hazır YOLO bunu bilmez. Açık duman/alev veri setiyle (ör. D-Fire; lisans kontrol edilecek) ayrı bir model eğitilir ve birkaç saniyelik süreklilik aranır. | Zor | Orta. Buhar, toz, gün batımı ve kırmızı nesneler karışabilir. | KRITIK (insan doğrulamasıyla) |

### 12.2 Bilerek eklenmeyecek olay
- **"Uzun süre yalnız kalan öğrenci":** Kişinin sosyal davranışını izlemek anlamına gelir.
  Bu, madde 3'teki "davranış profili oluşturulmaz" ilkesiyle çelişir. Güvenlik açısından önemli olan
  durum (yerde hareketsiz kalma) zaten `IMMOBILE` ile karşılanıyor. Ayrı bir olay olarak eklenmez.

### 12.3 Diğer gelecek işler
Koridor ve giriş kapsamı, çoklu kamera, Jetson Orin Nano gibi Edge AI donanımında
ONNX/TensorRT ile çalıştırma, öğrenilmiş video sınıflandırıcıyla kavga tespiti,
saha pilotu (KVKK aydınlatma metni, veli onamı, MEB/okul izni sonrası).
