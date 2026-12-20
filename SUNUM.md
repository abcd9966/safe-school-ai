# SAFE SCHOOL AI — Sunum Taslağı (konuşma notları)

> 8 slaytlık akış. Demo ortadadır; en güçlü an canlı değerlendirme + dürüst
> silah değerlendirmesidir.

## Slayt 1 — Problem ve ilke
- Okul bahçesi kameralarından **gerçek zamanlı erken uyarı** — düşme, kavga,
  yasak bölgeye giriş, kalabalık.
- **Karar destek aracı, karar verici değil.** Her uyarı "olası olay"; insan doğrular.
- **Gizlilik odaklı:** yüz tanıma yok, kimlik yok, davranış profili yok. Dedektörler
  yalnızca iskelet/bbox dizileriyle çalışır (piksele erişmez) → video olmadan test edilebilir.

## Slayt 2 — Gizlilik ve etik (değiştirilemez kurallar)
- Saklama süresi (`retention.days`, otomatik temizlik), erişim kaydı (audit log), rol tabanlı yetki (operator/admin).
- İnsan doğrulaması zorunlu; sistem hiçbir olayı kendi "doğrulandı" yapamaz.
- Suçlayıcı dil yok ("şüpheli" değil, "olası düşme — kontrol ediniz").

## Slayt 3 — Mimari
```
[Video] → [YOLO-Pose + ByteTrack] → [TrackBuffer] → [Dedektörler] → [Alarm Yöneticisi]
                                                                          ↓
[Streamlit Panel] ← [FastAPI] ← [SQLite] ← [Gizlilik Katmanı] ←──────────┘
```
- Kural tabanlı dedektörler (BaseDetector arayüzü): INTRUSION/FALL/IMMOBILE/FIGHT/CROWD
  + VEHICLE/CLIMB/PANIC/UNATTENDED. Eşikler kişi boyuna normalize (uzak/yakın aynı).
- One-Euro keypoint yumuşatma: titremeyi bastırır, hızlı hareketlerde gecikmeyi minimumda tutar.

## Slayt 4 — CANLI DEMO (merkez)
```bash
python scripts/fetch_demo_video.py --which fall
python scripts/run_pipeline.py --source data/samples/fall.mp4 --db data/db/demo.db --config configs/demo.yaml
streamlit run dashboard/app.py
```
- Gerçek düşme videosu (UR Fall) → iskelet çizimi → INTRUSION (kapı önü bölgesi) → FALL.
- Panelde: olay listesi, önem, doğrulama butonları (YENİ→İNCELENİYOR→DOĞRULANDI/YANLIŞ_ALARM).
- Yedek: `data/db/dashboard_demo.db` (önceden hazır 3 olay, durum makinesini gösterir).

## Slayt 5 — Değerlendirme sonuçları (gerçek)
`outputs/eval_demo.md` (UR Fall fall-01, RTX 3050):

| Olay | Recall | Precision | Gecikme | Hedef |
|---|---:|---:|---:|---|
| FALL | %100 | %100 | 3.55 sn | R≥%85, P≥%80, ≤5 sn ✓ |
| INTRUSION | %100 | %100 | 3.83 sn | R≥%95, ≤5 sn ✓ |
| İşlem hızı | — | — | CPU 12,1 FPS (GPU 49,8; 4 model açık 12,5) | ≥10 FPS ✓ |

> Not: Tek demo klibi; geniş saha değerlendirmesi gelecek iş. Ama boru hattının
> uçtan uca ve gerçek veride çalıştığını kanıtlar.

## Slayt 6 — Silah tespiti: dürüst değerlendirme (güçlü an)
- Model eğitildi (yolo11m): katalog val setinde precision %92 / recall %86.
- **Ama etik kapıdan geçemedi.** Zor negatif testi (telefon/sopa/oyuncak):
  - conf=0.50 → recall ~%85 ama zor negatif yanlış alarm %15 (telefonu "handgun" sanıyor).
  - conf=0.70 → yanlış alarm %0 ama recall ~%63'e çöküyor.
  - **Tek eşik ikisini birden sağlayamıyor.** (`PROFILE_RTX3050.md`, işaretli görseller.)
- Karar: modül **kapalı**. "Kaçırılan alarmın bedeli yüksek ama yanlış panik de güveni yıkar."
- Bu, projenin bilimsel/etik titizliğini gösterir: kötü modeli sahaya sürmedik.
- **Sonrası (çözüm):** sorun kapasite değil domaindi. Model el kırpıntıları üzerinde
  yeniden eğitildi (`runs/weapon_crop_full/best.pt`): held-out 10.345 kırpıntıda eşik
  0,36'da recall %86,0 / yanlış alarm %4,7. Olay düzeyi video testi yapılana kadar
  modül yine kapalı.

## Slayt 7 — Teknik olgunluk
- 409 birim testi (her dedektör için sentetik pozitif+negatif), ruff temiz.
- Gizlilik kuralları testle korunur. Tamamen yerel/internetsiz çalışır (ağırlıklar hariç).
- Config odaklı: koda gömülü sabit yok; tüm eşikler `configs/`.

## Slayt 8 — Gelecek işler
- Silah/duman modellerini olay düzeyinde gerçek video ve zor negatiflerle ölçüp pilotta açmak.
- Geniş saha değerlendirmesi, çoklu kamera, Edge AI (Jetson/ONNX).
- Saha pilotu: KVKK aydınlatma, veli onamı, okul/MEB izni.

---
### Demo çökerse (yedek sırası)
1. `data/db/dashboard_demo.db` ile paneli göster (olaylar hazır).
2. `outputs/eval_demo.md` ve `PROFILE_RTX3050.md` sonuç tablolarını göster.
3. `outputs/weapon_hard_neg_annotated/` işaretli yanlış alarm görsellerini göster.
