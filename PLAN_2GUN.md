# 2 Günlük Plan — Sınıf Sunumuna Hazırlık

> Hedef: 2 günün sonunda sınıfta **çalışır bir demo** + dürüst bir değerlendirme
> sunumu. 3. gün yalnızca prova/yedek.

## Bugünkü teşhis (durum tespiti)

**İyi haber — çekirdek kod hazır ve sağlam:**
- pipeline, 5+ dedektör (INTRUSION/FALL/IMMOBILE/FIGHT/CROWD + VEHICLE/CLIMB/PANIC/UNATTENDED), alarm yöneticisi, privacy, storage (SQLite), API (FastAPI+WS), dashboard (Streamlit, 498 satır), evaluation.
- **336 birim testi geçiyor, ruff temiz** (plan tarihindeki sayı; 2026-12-20 itibarıyla 409). `evaluate.py` CLAUDE.md Bölüm 9 metrik tablosunu üretiyor. FPS 11.58 (≥10 hedefi ✓).

**İki gerçek engel:**
1. **DEMO VİDEOSU YOK.** `data/samples/ornek.mp4` boş gri bir placeholder — pose dedektörü 40 karede 0 kişi buluyor. Yani eval raporunda FALL recall %0. Sunumda gösterilecek canlı/gerçek görüntü yok. **1 numaralı risk.**
2. **WEAPON modülü hedefleri tutturamıyor** (doğrulandı): tek eşik recall≥%85 ∧ FP≈0'ı birden sağlayamıyor. Yeniden eğitim 2 güne sığmaz.

## Strateji

- **Silahı kovalama.** 2 günde yeniden eğitim + yeni veri toplama imkansız. Bunun yerine weapon'ı *"titizlikle değerlendirildi, etik kapıdan geçemedi, bu yüzden kapalı"* diye sun — bu akademik olarak **güçlü** bir hikaye (bilimsel yöntem + etik).
- **Çekirdek sistemi gerçek görüntüyle çalışır göster.** Asıl sunum yıldızı bu.
- Her şeyin **garantili bir yedeği** olsun (sentetik veri + önceden kaydedilmiş klip), canlı demo çökse bile sunum ayakta kalsın.

---

## ✅ GÜN 1 — TAMAMLANDI (gerçek veride çalışan demo)

**Sonuç:** UR Fall açık veri setinden gerçek düşme videosu (`scripts/fetch_demo_video.py`)
→ pose → dedektörler → alarm → DB → dashboard. İki olay gerçek videoda doğrulandı
(`outputs/eval_demo.md`, `configs/demo.yaml`, `data/labels/demo.csv`):

| Olay | Recall | Precision | Gecikme | Hedef | Durum |
|---|---:|---:|---:|---|:--:|
| FALL | %100 | %100 | 3.55 sn | R≥%85, P≥%80, ≤5sn | ✓ |
| INTRUSION | %100 | %100 | 3.83 sn | R≥%95, ≤5sn | ✓ |

> Not: tek demo klibi; geniş saha değerlendirmesi gelecek iş. Ama boru hattının
> uçtan uca gerçek veride çalıştığını kanıtlar.

<details><summary>Orijinal Gün 1 adımları</summary>

## GÜN 1 — Çalışan uçtan uca demo

**1.1 Demo görüntüsü edin (en kritik, önce bu).**
- 3 kısa klip (10–20 sn, telefon/webcam, onamlı aktör — CLAUDE.md Bölüm 10'a uygun):
  - `fall.mp4`: biri yere düşüyor (FALL + IMMOBILE).
  - `intrusion.mp4`: biri tanımlı yasak bölgeye giriyor (INTRUSION).
  - `fight.mp4`: iki kişi itişiyor (FIGHT).
- Alternatif: açık veri seti klibi (UR Fall / Le2i düşme, RWF-2000 kavga — lisans kontrollü).
- `data/samples/` altına koy, eski boş `ornek.mp4`'ü değiştir.

**1.2 Pose tespitini doğrula.** Her klipte `run_pipeline.py --source <klip> --show` ile iskeletlerin çizildiğini gör. Çözünürlük düşükse klibi 640px'e ölçekle.

**1.3 Dedektör eşiklerini gerçek klibe göre ayarla.** `configs/default.yaml`'daki eşikleri klipler olayı tetikleyecek şekilde ince ayarla. `evaluate.py --sweep-param ... --sweep-values ...` ile tarama yap.

**1.4 Bölge tanımla.** INTRUSION için `zones` poligonunu demo klibine göre ayarla (normalize koordinat).

**Gün 1 kabul kriteri:** `evaluate.py` gerçek kliplerde FALL/FIGHT/INTRUSION için **>0 recall** veriyor; `data/db/events.db`'de olaylar oluşuyor.

</details>

---

## ✅ GÜN 2 — büyük ölçüde TAMAMLANDI

- Değerlendirme raporu: `outputs/eval_demo.md` (gerçek sayılar). ✓
- Sunum taslağı: `SUNUM.md` (8 slayt + yedek sırası). ✓
- WEAPON dürüst hikayesi: `PROFILE_RTX3050.md` + `outputs/weapon_hard_neg_annotated/`. ✓
- README demo bölümü (net komutlar) + `scripts/fetch_demo_video.py` (yeniden üretilebilir). ✓
- Dashboard yedeği: `data/db/dashboard_demo.db` (durum makinesini gösteren 3 olay). ✓

**Kalan (kullanıcı eliyle):** canlı demo provası (2 kez baştan sona çalıştır),
slaytları `SUNUM.md`'den üret, isteğe bağlı ekran-kaydı yedeği.

<details><summary>Orijinal Gün 2 adımları</summary>

## GÜN 2 — Cila, sunum, prova

**2.1 Dashboard demo akışı.** `run_pipeline.py --db` ile olayları üret → `streamlit run dashboard/app.py` ile göster. Olay listesi, canlı önizleme, doğrulama butonları (YENİ→İNCELENİYOR→DOĞRULANDI/YANLIŞ_ALARM) çalışıyor mu kontrol et. Gizlilik (baş bulanıklaştırma) demo'da görünür olsun.

**2.2 Değerlendirme raporu — gerçek sayılar.** `evaluate.py` çıktısını (`outputs/eval_report.md`) sunum tablosuna dönüştür. CLAUDE.md Bölüm 9 hedefleriyle karşılaştır.

**2.3 WEAPON dürüst hikayesi.** `PROFILE_RTX3050.md`'deki recall×FP tablosu + işaretli yanlış alarm görselleri (`outputs/weapon_hard_neg_annotated/`) → "neden kapalı" slaytı. Bu, etik kapı + bilimsel titizlik vurgusu.

**2.4 Sunum materyali.** 5–8 slaytlık özet: problem, gizlilik/etik ilkeler, mimari, canlı demo, değerlendirme sonuçları, weapon değerlendirmesi (dürüst), gelecek işler.

**2.5 README demo bölümü + ekran görüntüleri.** Jüri/hoca kendi çalıştırabilsin diye net komutlar.

**2.6 Prova + yedek.** Demo'yu baştan sona 2 kez çalıştır. Canlı demo çökerse diye: (a) önceden kaydedilmiş ekran videosu, (b) `make_synthetic.py` ile dedektörlerin deterministik tetiklendiği yedek.

**Gün 2 kabul kriteri:** Tek komutla (veya net adımlarla) demo baştan sona çalışıyor; slaytlar + eval raporu + weapon görselleri hazır; en az bir yedek senaryo test edilmiş.

</details>

---

## Kapsam dışı (bilinçli — 2 güne sığmaz, sunuma gerekmez)
- WEAPON / SMOKE_FIRE yeniden eğitimi (dürüstçe "kapalı" sunulacak).
- Çoklu kamera, RTSP, Jetson/ONNX dağıtımı.
- Saha pilotu (KVKK/veli onamı) — yalnızca "gelecek işler" slaytında.

## Riskler
- **Düşük çözünürlüklü/uzak demo klibinde pose zayıf olabilir** → klipleri yakın ve iyi ışıkta çek, 640px'e ölçekle.
- **Canlı webcam demo'su sınıfta çökebilir** → birincil demo önceden kaydedilmiş klip olsun, canlı webcam yalnızca "bonus".
- **Eşik ayarı bir olayı kaçırabilir** → her olay için 1'den fazla klip çek.
