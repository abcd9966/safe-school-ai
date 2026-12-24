#!/usr/bin/env bash
# Docker Compose uctan uca testi: imaji kurar, API + panel + TLS vekilini
# baslatir, kullanici olusturur, TLS uzerinden saglik/hazirlik, yetki,
# olay listesi, /metrics ve panel erisimini dogrular; sonunda kapatir.
#
#   bash scripts/e2e_docker.sh            # SQLite
#   SAFESCHOOL_DB_PASSWORD=... bash scripts/e2e_docker.sh --postgres
#
# Not: Ilk kurulumda Docker imajlari (python, caddy, postgres) indirilir;
# calisan sistem bundan sonra internetsiz calisir.
set -euo pipefail

COMPOSE=(docker compose -f docker-compose.yml)
if [[ "${1:-}" == "--postgres" ]]; then
  COMPOSE+=(-f docker-compose.postgres.yml)
fi
KEY="e2e-$(date +%s)-$RANDOM"
BASE="https://localhost"
CURL=(curl --silent --show-error --fail --insecure --max-time 10)

cleanup() { "${COMPOSE[@]}" down --remove-orphans >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "[1/6] Imaj kuruluyor ve servisler baslatiliyor"
"${COMPOSE[@]}" up -d --build api dashboard proxy

echo "[2/6] API hazir olana kadar bekleniyor"
for _ in $(seq 1 60); do
  if "${CURL[@]}" "$BASE/api/health" >/dev/null 2>&1; then break; fi
  sleep 2
done
"${CURL[@]}" "$BASE/api/health" | grep -q '"ok"'

echo "[3/6] Kullanici olusturuluyor"
"${COMPOSE[@]}" exec -T api sh -c \
  "python scripts/create_user.py --db \"\$SAFESCHOOL_DB\" --username e2e_operator --api-key '$KEY'"

echo "[4/6] Yetki ve uc noktalar (TLS uzerinden)"
code=$(curl --silent --insecure -o /dev/null -w '%{http_code}' "$BASE/api/events")
[[ "$code" == "401" ]] || { echo "Anahtarsiz istek 401 olmaliydi: $code"; exit 1; }
"${CURL[@]}" -H "X-API-Key: $KEY" "$BASE/api/events" | grep -q '^\['
"${CURL[@]}" "$BASE/api/health/ready" | grep -q '"database":true'
"${CURL[@]}" -H "Authorization: Bearer $KEY" "$BASE/api/metrics" | grep -q '^safeschool_up 1'

echo "[5/6] Guvenlik basliklari"
headers=$(curl --silent --insecure -D - -o /dev/null "$BASE/api/health")
grep -qi 'strict-transport-security' <<<"$headers"
grep -qi 'x-content-type-options: nosniff' <<<"$headers"

echo "[6/6] Operator konsolu ve ayar paneli"
"${CURL[@]}" -L "$BASE/" | grep -q 'Operatör Konsolu'
"${CURL[@]}" "$BASE/api/console/console.js" | grep -q 'ws/alerts'
"${CURL[@]}" "$BASE/panel/" | grep -qi 'streamlit'

echo "Uctan uca test BASARILI"
