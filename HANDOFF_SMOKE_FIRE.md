# Brifing: SMOKE_FIRE eğitimini bu bilgisayarda başlat

Bu dosyayı yeni bir Claude Code oturumuna yapıştırın (veya `cat` edip okutun).
Aşağıdakiler, SAFE SCHOOL AI projesinin başka bir bilgisayarda (bu makinede,
RTX 3060 ile) sürdürülen bir alt görevinin özetidir — o oturum bu konuşmayı
hatırlamaz, bu yüzden gerekli bağlamı burada veriyoruz.

## Proje

SAFE SCHOOL AI — okul bahçesi kameralarından gerçek zamanlı güvenlik olayı
tespiti yapan bir prototip (CLAUDE.md'ye bakın). Şu an **SMOKE_FIRE**
(duman/alev tespiti) modülü için gerçek bir YOLO modeli eğitiliyor.

## Bu bilgisayarda hazır olanlar

- Proje klasörü USB ile buraya kopyalandı.
- `data/raw/smoke_fire_datasets/fasdd_cv/` altında **FASDD_CV** veri seti
  (95.314 görsel + etiket, YOLO formatı, `images/`+`labels/`) zaten var —
  ayrıca indirmeye GEREK YOK. Bu, ScienceDB'den (orijinal, küçültülmemiş
  çözünürlükte) indirilmiş, Hugging Face'teki 640px'e küçültülmüş
  aynasından KASITLI OLARAK kaçınılmış bir veri setidir (küçük/uzak
  duman-alev tespiti için çözünürlük önemli).

## Yapılacak iş

1. Python ortamını kurun (henüz kurulmadıysa):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -e ".[pose]"
   ```

2. GPU'nun (RTX 3060) CUDA ile çalıştığını doğrulayın:
   ```powershell
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```
   `False` dönerse CUDA'lı PyTorch'a geçin:
   ```powershell
   pip install torch torchvision --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu124
   ```

3. Eğitimi başlatın:
   ```powershell
   python scripts/train_smoke_fire.py `
       --source data/raw/smoke_fire_datasets/fasdd_cv `
       --val-ratio 0.15 --test-ratio 0.15 --split-seed 42 `
       --epochs 150 --imgsz 640 --device 0
   ```
   **`--imgsz 640` önemli** — 320 değil. Veriyi bilerek yüksek çözünürlüklü
   tuttuk, 320 kullanmak bunu boşa harcar.

4. **Kesilirse** (başka bilgisayarda WEAPON eğitimi sırasında tekrarlayan,
   sebebi tam çözülememiş ama zararsız hale getirilmiş bir ortam
   tuhaflığı yaşadık — burada da olabilir): `runs/detect/train/weights/
   last.pt` checkpoint'i kaydedilmiş olur. Devam ettirin:
   ```powershell
   python scripts/resume_training.py --weights runs/detect/train/weights/last.pt
   ```
   Bu script, aynı komutun yanlışlıkla iki kez (ikiz süreç olarak)
   başlamasına karşı bir kilit dosyası kullanır — `source activate`
   yerine doğrudan `.venv\Scripts\python.exe` ile çağırmak bu ikizlenmeyi
   ENGELLEMEDİ (denendi), ama kilit dosyası sorunu zararsız hale getirdi.
   Panik yapmayın, sadece her "killed" durumunda yukarıdaki komutu tekrar
   çalıştırın.

## Sınıf şeması

`smoke=0, fire=1` (`scripts/train_smoke_fire.py` `CLASS_NAMES`). FASDD'nin
kendi etiketleri ters sırada (`fire=0, smoke=1`) ama `scripts/
import_fasdd_cv.py` bunu zaten düzeltip dönüştürdü — bu veri setinde
tekrar bir şey yapmaya gerek yok.

## Hedefler (CLAUDE.md Bölüm 2.1, WEAPON için yazılmış ama aynı mantık)

Recall ≥%85, Precision ≥%90. Eğitim bitince
`model.val(data=..., split='test')` ile sınıf bazında (smoke/fire ayrı
ayrı) test setinde ölçün — train=val ile ölçülen sayılar güvenilir değildir.

## Diğer bilgisayardaki WEAPON eğitiminin durumu (referans)

Aynı günlerde, diğer makinede (RTX 3050) WEAPON modülü için 150 epoch'luk
bir eğitim tamamlandı: genel Precision 0.892, Recall 0.786 — recall
açığının neredeyse tamamı `handgun` sınıfından kaynaklanıyordu (knife ve
long_gun hedefe yakın/ulaşmıştı). Şu an gerçek (stok fotoğraf/CGI değil)
handgun veri seti aranıyor (Monash Gun Dataset, YouTube-GDD, HGP gibi
adaylar bulundu, çoğu Google Drive üzerinden manuel indirme gerektiriyor).
