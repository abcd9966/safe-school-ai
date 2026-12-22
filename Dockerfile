# SAFE SCHOOL AI - tek imaj; pipeline/api/panel servisleri docker-compose.yml
# icinde ayni imaji farkli komutlarla calistirir.
FROM python:3.11-slim

WORKDIR /app

# opencv-python'un calismasi icin gereken sistem kutuphaneleri.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
COPY dashboard ./dashboard
COPY configs ./configs

RUN pip install --no-cache-dir -e ".[full,postgres]"

# Model agirligi, konteyner disindan (host) hacim olarak baglanabilir;
# yoksa Ultralytics ilk calistirmada otomatik indirir (internet gerektirir).
VOLUME ["/app/data", "/app/outputs"]

CMD ["python", "-m", "safeschool", "--help"]
