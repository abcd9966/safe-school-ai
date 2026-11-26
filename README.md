# SAFE SCHOOL AI

Okul bahçesi kameraları için gizlilik odaklı, karar destek amaçlı bir erken uyarı sistemi
prototipi. Mimari, kapsam ve değiştirilemez gizlilik kuralları için `CLAUDE.md`'ye bakın.

> Durum: Faz 0 — proje iskeleti.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e .[dev]
```

Görüntü işleme (`opencv-python`, `ultralytics`, `torch`), API (`fastapi`, `uvicorn`),
panel (`streamlit`) ve depolama (`sqlalchemy`) bağımlılıkları ayrı `extras` olarak
tutulur; ilgili faz başladığında kurulur:

```bash
pip install -e .[capture]     # Faz 1+ (video okuma: opencv, numpy)
pip install -e .[pose]        # Faz 2+ (YOLO-Pose: ultralytics, torch)
pip install -e .[vision]      # capture + pose
pip install -e .[api]         # Faz 6+
pip install -e .[dashboard]   # Faz 7+
pip install -e .[storage]     # Faz 5+
pip install -e .[full]        # tümü birden
```

## Çalıştırma

```bash
python -m safeschool --help
python -m safeschool --config configs/default.yaml
```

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

Bu proje gerçek öğrenci görüntüsü kullanmaz, kimlik/yüz tanıma yapmaz ve otomatik acil
durum araması yapmaz. Ayrıntılar için `CLAUDE.md` Bölüm 3.

## Lisans notu

`ultralytics` AGPL-3.0 lisanslıdır. Yerel prototip için sorun değildir; ticari veya
kapalı kaynak dağıtıma geçmeden önce lisans yeniden değerlendirilmelidir.

## Bilinen sınırlamalar

- Prototip tek kamera / tek makine için tasarlanmıştır, çoklu kamera desteği yoktur.
- Silah tespiti (`WEAPON`) henüz yoktur, Faz 10'da eklenecektir.
- Değerlendirme script'i (`scripts/evaluate.py`) Faz 8'de gelecektir.
