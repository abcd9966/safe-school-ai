# Claude Code Başlangıç Prompt'u — SAFE SCHOOL AI

> Kullanım: Boş bir klasöre `CLAUDE.md` dosyasını koy, Claude Code'u o klasörde başlat
> ve aşağıdaki çizgiler arasındaki metni ilk mesaj olarak yapıştır.

---

Merhaba. **SAFE SCHOOL AI** adlı, okul bahçesi kameraları için gizlilik odaklı bir yapay zekâ
erken uyarı sisteminin prototipini birlikte geliştireceğiz.

## Önce bunları yap
1. Proje klasöründeki `CLAUDE.md` dosyasını baştan sona oku. Mimari, kapsam, dizin yapısı,
   config şeması ve **değiştirilemez gizlilik kuralları** orada. Onunla çelişen hiçbir şey yapma.
2. Okuduktan sonra bana 5–10 maddelik kısa bir özet ver: ne anladığını ve belirsiz
   bulduğun noktaları yaz. Onayımı almadan koda başlama.

## Çalışma şekli
- Aşağıdaki fazları **sırayla** uygula. Her fazın sonunda dur:
  1. Testleri ve `ruff`u çalıştır,
  2. Ne yaptığını, nasıl denediğimi ve bilinen eksikleri 5–10 satırda özetle,
  3. Bir sonraki faza geçmek için onayımı bekle.
- Git deposu varsa her fazı ayrı bir commit olarak at (`faz-N: kısa açıklama`).
- Bir eşik, kütüphane veya tasarım konusunda emin değilsen tahmin etme; seçenekleri
  ve önerini yazıp sor.
- Sayısal eşikleri koda gömme; hepsi `configs/default.yaml` dosyasında olsun.
- Yüz tanıma, re-ID, ses, otomatik 112 araması veya kimlik saklama gibi bir şeyi
  "faydalı olur" diye bile ekleme.

## Fazlar

### Faz 0 — Proje iskeleti
- `CLAUDE.md`'deki dizin yapısını oluştur; `pyproject.toml`, `.gitignore`, `README.md` hazırla.
- `config.py`: YAML'ı pydantic v2 modelleriyle yükleyip doğrulasın; hatalı config'de açık hata versin.
- `logging_setup.py` ve `python -m safeschool --help` çalışan bir CLI yaz.
- **Kabul:** `pip install -e .[dev]` çalışıyor, `pytest` geçiyor (config testleri), `ruff check` temiz.

### Faz 1 — Video kaynağı
- `ingest/video_source.py`: webcam index, video dosyası ve RTSP desteklesin. Ayrı thread'de
  okuma, `max_fps` sınırı, zaman damgası, bağlantı koparsa geri çekilmeli yeniden bağlanma.
- Video dosyası bittiğinde temiz kapanış.
- **Kabul:** `scripts/run_pipeline.py --source data/samples/ornek.mp4 --show` ile
  ekranda görüntü ve gerçek FPS değeri görünüyor.

### Faz 2 — Kişi + poz tespiti ve takip
- `vision/pose_detector.py`: Ultralytics YOLO-Pose ile kişi bbox'ı ve 17 keypoint.
  Çıktı, kütüphaneden bağımsız kendi dataclass'ımız olsun (`PersonObservation`).
- `vision/tracker.py`: ByteTrack ile track ID (Ultralytics'in yerleşik tracker'ı yeterli).
- Debug overlay: bbox, iskelet, track ID, FPS.
- **Kabul:** Örnek videoda ID'ler kısa kapanmalarda korunuyor. CPU'da nano modelle FPS
  ölçümünü raporla.

### Faz 3 — Zaman analizi ve olay dedektörleri
- `analysis/track_buffer.py`: Her track için son N saniyelik gözlem geçmişi; kaybolan
  track'lerin temizlenmesi.
- `analysis/geometry.py`: Gövde açısı, bbox yüksekliğine göre normalize mesafe/hız,
  nokta-poligon testi, ayak noktası.
- `scripts/make_synthetic.py`: Ayakta duran, yürüyen, düşen, yerde hareketsiz kalan,
  iki kişinin itiştiği ve kalabalık oluşan durumlar için sentetik keypoint dizileri üretsin.
- Dedektörleri **bu sırayla** yaz, her biri `BaseDetector` arayüzünü uygulasın ve
  yalnızca gözlem dizileriyle çalışsın:
  1. `intrusion.py` — poligon + saat çizelgesi + minimum bekleme süresi
  2. `fall.py` — `FALL` ve ardından `IMMOBILE`
  3. `crowd.py` — bölgesel yoğunluk ve artış hızı
  4. `fight.py` — yakınlık + bilek hızı + süreklilik. Oyun ve şakalaşmayla karışma
     riskini kodda yorum olarak belirt.
- Her dedektör bir `EventCandidate` döndürsün: tür, skor, ilgili track'ler, tetikleyen ölçümler.
- **Kabul:** Her dedektör için sentetik veriyle pozitif **ve** negatif birim testleri geçiyor
  (ör. yere çömelen veya oturan kişi `FALL` üretmemeli).

### Faz 4 — Alarm yöneticisi
- `alerts/models.py`: `Severity`, `EventStatus`, `EventCandidate`, `Event`.
- `alerts/manager.py`: k-of-n zamansal doğrulama, aynı olay/bölge için cooldown,
  önem ataması (`FALL`→`IMMOBILE` yükseltmesi, uzun süren `FIGHT`→`KRITIK`),
  `CLAUDE.md`'deki durum makinesi ve zaman aşımı.
- **Kabul:** Tek karelik gürültünün alarm üretmediği, cooldown'un tekrarları bastırdığı
  ve geçersiz durum geçişlerinin reddedildiği testler geçiyor.

### Faz 5 — Gizlilik katmanı ve kayıt
- `privacy/anonymize.py`: Baş bölgesini keypoint'lerden (burun, gözler, kulaklar)
  hesaplayıp bulanıklaştır. Keypoint güveni düşükse bbox'ın üst kısmını kullanacak bir
  yedek kuralı olsun.
- Snapshot kaydetme fonksiyonu yalnızca anonimleştirilmiş görüntü kabul etsin
  (tip veya bayrakla zorunlu kıl).
- `storage/`: SQLAlchemy modelleri (`events`, `audit_log`, `users`) ve repository.
- `privacy/retention.py`: Süresi dolan görselleri silen, CLI'dan ve zamanlayıcıdan
  çağrılabilen temizlik görevi.
- `pipeline.py`: Faz 1–5'i uçtan uca bağla.
- **Kabul:** Örnek videoda olaylar veritabanına yazılıyor, kaydedilen her snapshot'ta baş
  bulanık. Anonimleştirilmemiş kaydın reddedildiğini ve retention silmesini doğrulayan testler var.

### Faz 6 — FastAPI
- Endpoint'ler: `GET /health`, `GET /events` (filtre: tür, önem, durum, tarih),
  `GET /events/{id}`, `PATCH /events/{id}/status`, `GET /events/{id}/snapshot`,
  `WS /ws/alerts` (yeni olaylar canlı).
- API anahtarı ile yetkilendirme, `operator` ve `admin` rolleri.
- Görüntüleme ve durum değişikliklerini `audit_log`'a yaz.
- **Kabul:** `TestClient` ile entegrasyon testleri geçiyor. `/docs` sayfası açılıyor.

### Faz 7 — Streamlit kontrol paneli
- Sayfalar: **Canlı** (overlay'li önizleme + son uyarılar), **Olaylar** (filtreli liste,
  detay, "İnceleniyor / Doğrulandı / Yanlış alarm" butonları), **Metrikler**
  (türe göre olay sayısı, yanlış alarm oranı), **Ayarlar** (bölge poligonlarını görsel
  üzerinde tanımlama, eşikleri görüntüleme).
- Bir olay `DOGRULANDI` ve `KRITIK` olduğunda, okulun acil durum prosedürünü gösteren
  bir **kontrol listesi** çıksın (112'yi ara, nöbetçi öğretmeni bilgilendir vb.).
  Sistem kendisi arama yapmaz.
- Tüm metinler Türkçe ve suçlayıcı olmayan bir dille yazılsın.
- **Kabul:** API çalışırken panel olayları listeliyor ve durum güncelleyebiliyor.

### Faz 8 — Değerlendirme
- Etiket formatı: `data/labels/*.csv` → `video, event_type, start_s, end_s`.
- `scripts/evaluate.py`: Videoları pipeline'dan geçirip olay bazında eşleştirme yapsın
  (zaman örtüşmesiyle) ve şunları hesaplasın: precision, recall, kamera-saat başına yanlış
  alarm, ortalama/maks gecikme, FPS.
- Sonucu `outputs/eval_report.md` olarak, `CLAUDE.md`'deki hedef tablosuyla karşılaştırmalı yaz.
- Eşik ayarı için config'deki bir eşiği aralıkta tarayan basit bir `--sweep` seçeneği ekle.
- **Kabul:** Sentetik veya örnek etiketli veriyle rapor üretiliyor.

### Faz 9 — Performans ve dokümantasyon
- Profil çıkar ve darboğazları raporla. ONNX dışa aktarma seçeneği ekle (Edge AI
  hazırlığı; TensorRT şimdilik yok).
- `Dockerfile` ve `docker-compose.yml` (pipeline + API + panel).
- `README.md`: kurulum, çalıştırma, config açıklaması, gizlilik ilkeleri, lisans notu
  (Ultralytics AGPL-3.0), bilinen sınırlamalar.
- **Kabul:** Temiz bir ortamda README adımlarıyla sistem ayağa kalkıyor.

### Faz 10 — Silah tespiti modülü (`WEAPON`)
> Bu faza yalnızca Faz 8'deki değerlendirme altyapısı çalışıyorsa geç. Ayrıntılar
> `CLAUDE.md` Bölüm 2.1'de.
- `vision/hand_crops.py`: Bilek keypoint'lerinden, tam çözünürlüklü kareden, kişi boyuna göre
  normalize el bölgesi kırpıntıları üret.
- `vision/weapon_detector.py`: Kırpıntılar üzerinde çalışan, `handgun / long_gun / knife`
  sınıflı bir YOLO dedektörü için arayüz. Model ağırlığı config'den gelsin.
- `scripts/train_weapon.py`: Veri setlerini YOLO formatına çeviren ve fine-tune eden bir eğitim scripti.
  Zor negatif klasörünü (telefon, şemsiye, sopa vb.) ayrıca desteklesin.
- `analysis/detectors/weapon.py`: Aynı track'te k-of-n doğrulama, kamera bazında
  açma/kapama, her zaman `KRITIK`.
- Panelde silah uyarısı için ayrı, belirgin bir uyarı kartı göster: el kırpıntısı, baş bulanık tam kare,
  skor ve "Doğrula / Yanlış alarm" butonları. Doğrulanınca lockdown + 112 kontrol listesi açılsın.
- `evaluate.py`'yi silah için genişlet: mesafeye, ışığa ve zor negatif türüne göre ayrı precision/recall.
- **Kabul:** Model ağırlığı olmadan da modül testleri sahte (mock) dedektörle geçiyor.
  Eğitim scripti küçük bir örnek setle uçtan uca çalışıyor. Değerlendirme raporunda silah bölümü var.

## Başla
`CLAUDE.md`'yi oku, özetini ve sorularını yaz, sonra onayımı bekle.

---
