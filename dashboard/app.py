"""SAFE SCHOOL AI - Streamlit kontrol paneli.

CLAUDE.md Bolum 4: panel FastAPI uzerinden olaylara erisir, SQLite'a
dogrudan baglanmaz. Tum metinler Turkce ve suclayici olmayan bir dille
yazilir (CLAUDE.md Bolum 3 madde 5): "Olası düşme tespit edildi — kontrol
ediniz" gibi.

Sayfalar: Canlı, Olaylar, Metrikler, Sistem, Ayarlar.
Tasarim dili `site/index.html` tanitim sitesiyle ortaktir (koyu arduvaz +
teal aksan, onem renkleri BILGI mavi / UYARI amber / KRITIK kirmizi).
"""

from __future__ import annotations

import html
import io
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
import yaml
from PIL import Image, ImageDraw
from pydantic import ValidationError

from safeschool.alerts.models import EventStatus, EventType, Severity
from safeschool.config import ScheduleConfig, ScheduleWindowConfig, load_config

EVENT_TYPES = [t.value for t in EventType]
SEVERITIES = [s.value for s in Severity]
STATUSES = [s.value for s in EventStatus]

EMERGENCY_CHECKLIST = (
    "112'yi arayın.",
    "Okulun kilitlenme (lockdown) prosedürünü başlatın.",
    "Okul müdürünü / nöbetçi yöneticiyi bilgilendirin.",
    "Olay bölgesine yetkili personel yönlendirin.",
)

# --------------------------------------------------------------------------
# Turkce etiketler (kodlar API/DB'de degismez; yalnizca gosterim)
# --------------------------------------------------------------------------

TYPE_LABEL = {
    "INTRUSION": "Yasak bölgeye giriş",
    "FALL": "Düşme",
    "IMMOBILE": "Yerde hareketsiz kalma",
    "FIGHT": "Kavga / itişme",
    "CROWD": "Ani kalabalık",
    "WEAPON": "Silah / kesici alet",
    "VEHICLE": "Araç girişi",
    "CLIMB": "Duvar / çit tırmanma",
    "PANIC": "Ani dağılma",
    "UNATTENDED": "Sahipsiz nesne",
    "SMOKE_FIRE": "Duman / alev",
}
# "Olası ... tespit edildi — kontrol ediniz" kalibi icin
ALERT_PHRASE = {
    "INTRUSION": "Olası yasak bölgeye giriş",
    "FALL": "Olası düşme",
    "IMMOBILE": "Olası yerde hareketsiz kalma",
    "FIGHT": "Olası kavga / itişme",
    "CROWD": "Olası ani kalabalık",
    "WEAPON": "Olası silah / kesici alet",
    "VEHICLE": "Olası araç girişi",
    "CLIMB": "Olası duvar / çit tırmanma",
    "PANIC": "Olası ani dağılma",
    "UNATTENDED": "Olası sahipsiz nesne",
    "SMOKE_FIRE": "Olası duman / alev",
}
SEV_LABEL = {"BILGI": "BİLGİ", "UYARI": "UYARI", "KRITIK": "KRİTİK"}
STATUS_LABEL = {
    "YENI": "Yeni",
    "INCELENIYOR": "İnceleniyor",
    "DOGRULANDI": "Doğrulandı",
    "YANLIS_ALARM": "Yanlış alarm",
    "ZAMAN_ASIMI": "Zaman aşımı",
}
ALL = "Tümü"

_SEV_COLOR = {"BILGI": "#5aa2ff", "UYARI": "#f3ab3d", "KRITIK": "#ff6258"}
_STATUS_COLOR = {
    "YENI": "#5aa2ff",
    "INCELENIYOR": "#f3ab3d",
    "DOGRULANDI": "#ff6258",
    "YANLIS_ALARM": "#62778a",
    "ZAMAN_ASIMI": "#62778a",
}

PAGES = ("Canlı", "Olaylar", "Metrikler", "Sistem", "Ayarlar")
PAGE_SUB = {
    "Canlı": "Canlı izleme ve son olaylar",
    "Olaylar": "Olay akışı, doğrulama ve durum yönetimi",
    "Metrikler": "Olay dağılımı ve doğrulama kalitesi",
    "Sistem": "Modüllerin durumu ve ölçülen sonuçlar",
    "Ayarlar": "Teneffüs saatleri, bölgeler ve eşikler",
}

# --------------------------------------------------------------------------
# Tasarim sistemi
# --------------------------------------------------------------------------

_CSS = "<style>" + Path(__file__).with_name("theme.css").read_text(encoding="utf-8") + "</style>"


def _inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _chip(text: str, color: str) -> str:
    return f'<span class="chip" style="color:{color}">{_esc(text)}</span>'


def _sev_chip(severity: str) -> str:
    return _chip(SEV_LABEL.get(severity, severity), _SEV_COLOR.get(severity, "#5aa2ff"))


def _status_chip(status: str) -> str:
    return _chip(STATUS_LABEL.get(status, status), _STATUS_COLOR.get(status, "#62778a"))


def _type_label(event_type: str) -> str:
    return TYPE_LABEL.get(event_type, event_type)


def _sev_class(severity: str) -> str:
    return {"KRITIK": "crit", "UYARI": "warn", "BILGI": "info"}.get(severity, "info")


def _render_topbar(page: str) -> None:
    st.markdown(
        f'<div class="topbar"><div><div class="eyebrow">{_esc(PAGE_SUB[page])}</div>'
        f"<h1>{_esc(page)}</h1></div>"
        f'<div class="right"><span class="clock">{datetime.now():%d.%m.%Y · %H:%M}</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )


def _section(title: str) -> None:
    st.markdown(f'<div class="section-h">{_esc(title)}</div>', unsafe_allow_html=True)


def _empty(title: str, body: str = "") -> None:
    body = body.removeprefix("<br>")
    st.markdown(f'<div class="empty"><b>{_esc(title)}</b>{body}</div>', unsafe_allow_html=True)


def _render_kpis(events: list[dict]) -> None:
    """Aktif (henuz kesinlesmemis) olaylari onem seviyesine gore ozetler."""
    active = [e for e in events if e["status"] in ("YENI", "INCELENIYOR")]
    crit = sum(1 for e in active if e["severity"] == "KRITIK")
    warn = sum(1 for e in active if e["severity"] == "UYARI")
    new = sum(1 for e in events if e["status"] == "YENI")
    tiles = [
        ("k-crit", crit, "Kritik · aktif"),
        ("k-warn", warn, "Uyarı · aktif"),
        ("k-info", new, "Yeni · bekliyor"),
        ("", len(events), "Toplam olay"),
    ]
    cells = "".join(
        f'<div class="kpi {cls}"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>'
        for cls, val, lbl in tiles
    )
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# API istemcisi
# --------------------------------------------------------------------------


def _ensure_session_defaults() -> None:
    st.session_state.setdefault(
        "api_url", os.environ.get("SAFESCHOOL_API_URL", "http://localhost:8000")
    )
    st.session_state.setdefault("api_key", os.environ.get("SAFESCHOOL_API_KEY", ""))
    st.session_state.setdefault("just_confirmed_critical", None)


def _client() -> httpx.Client:
    return httpx.Client(
        base_url=st.session_state["api_url"],
        headers={"X-API-Key": st.session_state["api_key"]},
        timeout=3.0,
    )


def api_is_up() -> bool:
    try:
        with _client() as client:
            return client.get("/health", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


def api_list_events(**params: Any) -> list[dict] | None:
    query = {k: v for k, v in params.items() if v}
    try:
        with _client() as client:
            response = client.get("/events", params=query)
    except httpx.ConnectError:
        _empty(
            "API'ye bağlanılamadı",
            f"<br>Adres: <code>{_esc(st.session_state['api_url'])}</code><br>"
            "API'yi başlatın: <code>uvicorn safeschool.api.main:app_factory --factory</code>",
        )
        return None

    if response.status_code == 401:
        st.error("API anahtarı geçersiz veya eksik. Soldaki Bağlantı bölümünden girin.")
        return None
    try:
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPStatusError, ValueError):
        _empty(
            "Bu adreste SAFE SCHOOL API yanıt vermiyor",
            f"<br>Adres: <code>{_esc(st.session_state['api_url'])}</code> "
            f"(yanıt: {response.status_code}). Bu portu başka bir program kullanıyor "
            "olabilir; API'yi farklı bir portta başlatıp adresi soldaki Bağlantı "
            "bölümünden değiştirin.",
        )
        return None
    return data if isinstance(data, list) else []


def api_update_status(event_id: int, new_status: str) -> tuple[bool, str]:
    try:
        with _client() as client:
            response = client.patch(f"/events/{event_id}/status", json={"status": new_status})
    except httpx.ConnectError:
        return False, f"API'ye bağlanılamadı: {st.session_state['api_url']}"

    if response.status_code == 200:
        return True, ""
    try:
        detail = response.json().get("detail", "Bilinmeyen hata")
    except ValueError:
        detail = response.text
    return False, detail


def api_get_snapshot_bytes(event_id: int) -> bytes | None:
    try:
        with _client() as client:
            response = client.get(f"/events/{event_id}/snapshot")
    except httpx.ConnectError:
        return None
    if response.status_code == 200:
        return response.content
    return None


# --------------------------------------------------------------------------
# Ortak yardimcilar
# --------------------------------------------------------------------------


def _format_timestamp(value: float) -> str:
    return datetime.fromtimestamp(value).strftime("%d.%m.%Y %H:%M:%S")


def _render_emergency_checklist(event: dict) -> None:
    st.error(
        f"KRİTİK olay #{event['id']} ({_type_label(event['event_type'])}) "
        "doğrulandı. Acil durum kontrol listesini takip edin:"
    )
    for item in EMERGENCY_CHECKLIST:
        st.checkbox(item, key=f"checklist_{event['id']}_{item}")
    st.caption("Bu liste yalnızca bilgilendirme amaçlıdır; sistem otomatik arama yapmaz.")


# --------------------------------------------------------------------------
# Sayfa: Canli
# --------------------------------------------------------------------------


def _mini_event_html(event: dict) -> str:
    sev = event["severity"]
    return (
        f'<div class="evt mini {_sev_class(sev)}"><div class="head">'
        f'<span class="etype">{_esc(_type_label(event["event_type"]))}</span>'
        f"{_sev_chip(sev)}"
        f'<span class="etime">{_format_timestamp(event["created_at"])[11:]}</span>'
        f'</div><div class="meta">#{event["id"]} · {_esc(event["camera_id"])} · '
        f'{_esc(STATUS_LABEL.get(event["status"], event["status"]))}</div></div>'
    )


def _stream_src(url: str) -> str:
    """Kullanici yalnizca sunucu adresini girdiyse (or. http://localhost:8090)
    MJPEG yolunu ekler; kok adres goruntu degil HTML sayfasi dondurur."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    scheme, rest = url.split("://", 1)
    if "/" not in rest.rstrip("/"):
        return f"{scheme}://{rest.rstrip('/')}/stream"
    return url


def render_live_page() -> None:
    _render_topbar("Canlı")
    events = api_list_events()
    if events is not None:
        _render_kpis(events)

    left, right = st.columns([2, 1], gap="large")

    with left:
        _section("Canlı kamera akışı")
        stream_url = st.text_input(
            "MJPEG akış adresi",
            value=st.session_state.get(
                "stream_url", os.environ.get("SAFESCHOOL_STREAM_URL", "")
            ),
            placeholder="http://localhost:8090/stream",
            label_visibility="collapsed",
            help="run_pipeline.py --stream-port 8090 ile başlatılan işaretli akış",
        )
        st.session_state["stream_url"] = stream_url
        if stream_url:
            st.markdown(
                f'<div class="livewrap"><img src="{_esc(_stream_src(stream_url))}"></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "İşaretli canlı akış: iskelet, kutu ve olay bandı. Baş bölgeleri bulanıktır."
            )
        else:
            _empty(
                "Canlı akış bağlı değil",
                "<br>Proje klasöründe ayrı bir terminalde sistemi yayın moduyla başlatın:<br>"
                "<code>python scripts/run_pipeline.py --source data/samples/fall.mp4 "
                "--db data/db/events.db --stream-port 8090</code><br>"
                "Okul kamerası için <code>--source</code> yerine kameranın "
                "<code>rtsp://kullanici:parola@kamera-ip:554/stream</code> adresini yazın; "
                "sonra <code>http://localhost:8090/stream</code> adresini yukarıya girin.",
            )

    with right:
        _section("Son olaylar")
        auto_refresh = st.toggle("3 saniyede bir yenile", value=False)
        if events:
            st.markdown("".join(_mini_event_html(e) for e in events[:8]), unsafe_allow_html=True)
        elif events is not None:
            _empty("Henüz olay yok", "<br>Sistem bir olası olay bulduğunda burada görünür.")

    if auto_refresh:
        time.sleep(3)
        st.rerun()


# --------------------------------------------------------------------------
# Sayfa: Olaylar
# --------------------------------------------------------------------------


def _apply_status_change(event: dict, new_status: str) -> None:
    ok, error = api_update_status(event["id"], new_status)
    if not ok:
        st.error(f"Durum güncellenemedi: {error}")
        return

    st.success(f"#{event['id']} → {STATUS_LABEL.get(new_status, new_status)}")
    if new_status == EventStatus.CONFIRMED.value and event["severity"] == Severity.CRITICAL.value:
        st.session_state["just_confirmed_critical"] = event["id"]
    st.rerun()


def _event_header_html(event: dict) -> str:
    sev = event["severity"]
    zone = event.get("zone_name") or "—"
    phrase = ALERT_PHRASE.get(event["event_type"], event["event_type"])
    return (
        f'<div class="evt {_sev_class(sev)}"><div class="head">'
        f'<span class="eid">#{event["id"]}</span>'
        f'<span class="etype">{_esc(phrase)} tespit edildi — kontrol ediniz</span>'
        f"{_sev_chip(sev)}{_status_chip(event['status'])}"
        f'<span class="etime">{_format_timestamp(event["created_at"])}</span>'
        f'</div><div class="meta">Kamera: {_esc(event["camera_id"])} &nbsp;·&nbsp; '
        f"Bölge: {_esc(zone)} &nbsp;·&nbsp; Skor: {event['score']:.2f} &nbsp;·&nbsp; "
        f'Takip: {_esc(event["track_ids"])}</div></div>'
    )


def _render_status_actions(event: dict, key_prefix: str) -> None:
    current_status = event["status"]
    cols = st.columns([1, 1, 4])
    if current_status == EventStatus.NEW.value:
        if cols[0].button("İncelemeye al", key=f"{key_prefix}_review_{event['id']}"):
            _apply_status_change(event, EventStatus.UNDER_REVIEW.value)
    elif current_status == EventStatus.UNDER_REVIEW.value:
        if cols[0].button("Doğrulandı", key=f"{key_prefix}_confirm_{event['id']}", type="primary"):
            _apply_status_change(event, EventStatus.CONFIRMED.value)
        if cols[1].button("Yanlış alarm", key=f"{key_prefix}_false_{event['id']}"):
            _apply_status_change(event, EventStatus.FALSE_ALARM.value)
    else:
        st.caption("Durum kesinleşti, başka işlem yok.")

    if st.session_state.get("just_confirmed_critical") == event["id"]:
        _render_emergency_checklist(event)


def _render_event_card(event: dict) -> None:
    st.markdown(_event_header_html(event), unsafe_allow_html=True)
    with st.expander("Görüntü ve işlemler"):
        snapshot = api_get_snapshot_bytes(event["id"])
        if snapshot:
            st.image(snapshot, caption="Olay görüntüsü (baş bölgeleri bulanık)", width=360)
        else:
            st.caption("Bu olay için kayıtlı görüntü yok.")
        _render_status_actions(event, "evt")


def _crop_from_snapshot(snapshot_bytes: bytes, details: dict) -> Image.Image | None:
    try:
        x1, y1, x2, y2 = (int(details[k]) for k in ("crop_x1", "crop_y1", "crop_x2", "crop_y2"))
    except (KeyError, ValueError, TypeError):
        return None
    image = Image.open(io.BytesIO(snapshot_bytes)).convert("RGB")
    return image.crop((x1, y1, x2, y2))


def _render_weapon_card(event: dict) -> None:
    """CLAUDE.md Bolum 2.1: silah uyarisi ayri, belirgin bir kart olarak
    gosterilir -- el bolgesi kirpintisi, tam kare ve guven skoru."""
    details = event.get("details") or {}
    label = details.get("label", "bilinmiyor")

    st.markdown(
        f'<div class="evt crit"><div class="head">'
        f'<span class="eid">#{event["id"]}</span>'
        f'<span class="etype">Olası silah / kesici alet ({_esc(label)}) — kontrol ediniz</span>'
        f'{_sev_chip("KRITIK")}{_status_chip(event["status"])}'
        f'<span class="etime">{_format_timestamp(event["created_at"])}</span>'
        f'</div><div class="meta">Kamera: {_esc(event["camera_id"])} &nbsp;·&nbsp; '
        f"Güven: {event['score']:.2f} &nbsp;·&nbsp; "
        f"El bölgesi ve tam kare aşağıda; birkaç saniyede karar verin.</div></div>",
        unsafe_allow_html=True,
    )

    snapshot = api_get_snapshot_bytes(event["id"])
    if snapshot:
        cols = st.columns(2)
        hand_crop = _crop_from_snapshot(snapshot, details)
        with cols[0]:
            if hand_crop is not None:
                st.image(hand_crop, caption="El bölgesi kırpıntısı")
            else:
                st.caption("El kırpıntısının konumu kayıtlı değil.")
        with cols[1]:
            st.image(snapshot, caption="Tam kare (baş bölgeleri bulanık)")
    else:
        st.caption("Bu olay için kayıtlı görüntü yok.")

    _render_status_actions(event, "weapon")


def render_events_page() -> None:
    _render_topbar("Olaylar")

    cols = st.columns(4)
    event_type = cols[0].selectbox(
        "Tür", [ALL, *EVENT_TYPES], format_func=lambda v: TYPE_LABEL.get(v, v)
    )
    severity = cols[1].selectbox(
        "Önem", [ALL, *SEVERITIES], format_func=lambda v: SEV_LABEL.get(v, v)
    )
    status_filter = cols[2].selectbox(
        "Durum", [ALL, *STATUSES], format_func=lambda v: STATUS_LABEL.get(v, v)
    )
    camera_id = cols[3].text_input("Kamera", value="", placeholder="ör. bahce_1")

    events = api_list_events(
        event_type=None if event_type == ALL else event_type,
        severity=None if severity == ALL else severity,
        status=None if status_filter == ALL else status_filter,
        camera_id=camera_id or None,
    )
    if events is None:
        return
    _render_kpis(events)
    if not events:
        _empty("Filtreye uyan olay yok", "<br>Filtreleri genişletmeyi deneyin.")
        return

    for event in events:
        if event["event_type"] == EventType.WEAPON.value:
            _render_weapon_card(event)
        else:
            _render_event_card(event)


# --------------------------------------------------------------------------
# Sayfa: Metrikler
# --------------------------------------------------------------------------


def _bars_html(counts: dict[str, int], labels: dict[str, str]) -> str:
    top = max(counts.values()) if counts else 1
    rows = "".join(
        f'<div class="bar"><span>{_esc(labels.get(k, k))}</span>'
        f'<div class="track"><div class="fill" style="width:{v / top * 100:.1f}%"></div></div>'
        f'<span class="n">{v}</span></div>'
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1])
    )
    return f'<div class="bars">{rows}</div>'


def _count(events: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events:
        out[e[key]] = out.get(e[key], 0) + 1
    return out


def render_metrics_page() -> None:
    _render_topbar("Metrikler")
    events = api_list_events()
    if events is None:
        return
    _render_kpis(events)
    if not events:
        _empty("Henüz olay yok", "<br>Metrikler ilk olaylar kaydedildiğinde oluşur.")
        return

    left, right = st.columns(2, gap="large")
    with left:
        _section("Türe göre olay sayısı")
        st.markdown(_bars_html(_count(events, "event_type"), TYPE_LABEL), unsafe_allow_html=True)
    with right:
        _section("Durum dağılımı")
        st.markdown(_bars_html(_count(events, "status"), STATUS_LABEL), unsafe_allow_html=True)

    reviewed_statuses = (EventStatus.CONFIRMED.value, EventStatus.FALSE_ALARM.value)
    reviewed = [e for e in events if e["status"] in reviewed_statuses]
    false_alarms = [e for e in reviewed if e["status"] == EventStatus.FALSE_ALARM.value]
    st.write("")
    if reviewed:
        rate = len(false_alarms) / len(reviewed)
        st.markdown(
            f'<div class="kpis" style="grid-template-columns:repeat(3,1fr)">'
            f'<div class="kpi"><div class="val">{len(reviewed)}</div>'
            f'<div class="lbl">Değerlendirilen olay</div></div>'
            f'<div class="kpi k-crit"><div class="val">{len(false_alarms)}</div>'
            f'<div class="lbl">Yanlış alarm</div></div>'
            f'<div class="kpi k-warn"><div class="val">{rate:.0%}</div>'
            f'<div class="lbl">Yanlış alarm oranı</div></div></div>',
            unsafe_allow_html=True,
        )
    else:
        _empty(
            "Henüz değerlendirilmiş olay yok",
            "<br>Olaylar Doğrulandı ya da Yanlış alarm olarak işaretlendikçe "
            "yanlış alarm oranı burada görünür.",
        )


# --------------------------------------------------------------------------
# Sayfa: Sistem (config'ten modul durumu + olculmus sonuclar)
# --------------------------------------------------------------------------

# Cevrimdisi testlerde olculmus sonuclar (rapor Tablo 2). Panel bunlari
# yalnizca bilgi olarak gosterir; canli olaylardan hesaplanmaz.
MEASURED = {
    "fall": "UR Fall gerçek video: yakalama <b>%100</b>, kesinlik <b>%100</b>, "
    "gecikme <b>3,55 sn</b>",
    "intrusion": "UR Fall gerçek video: yakalama <b>%100</b>, gecikme <b>3,83 sn</b>",
    "fight": "RWF-2000 (400 video), kural + doğrulayıcı tam yol: yakalama <b>%72,0</b>, "
    "kesinlik <b>%83,2</b>, yanlış alarm <b>%14,5</b>",
    "weapon": "10.345 ayrılmış el kırpıntısı, eşik 0,36: yakalama <b>%86,0</b>, "
    "yanlış alarm <b>%4,7</b>",
    "smoke": "14.297 FASDD_CV test görüntüsü, eşik 0,40: alarm <b>%97,0</b>, "
    "yanlış alarm <b>%0,5</b>",
}


def _module_html(name: str, how: str, state: str, state_cls: str, result: str = "") -> str:
    res = f'<div class="res">Ölçülen: {result}</div>' if result else ""
    return (
        f'<div class="mod"><div class="name">{_esc(name)}</div>'
        f'<span class="state {state_cls}">{_esc(state)}</span>'
        f'<div class="how">{_esc(how)}</div>{res}</div>'
    )


def render_system_page() -> None:
    _render_topbar("Sistem")
    try:
        config = load_config("configs/default.yaml", overrides_path="configs/overrides.yaml")
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Config okunamadı: {exc}")
        return

    det = config.detectors
    zones = len(config.zones)
    fight_on = det.fight.verifier_weights is not None
    weapon_on = det.weapon.model_weights is not None and bool(det.weapon.enabled_cameras)
    smoke_on = det.smoke_fire.model_weights is not None

    st.markdown(
        '<div class="kpis">'
        f'<div class="kpi"><div class="val">{len(config.sources)}</div>'
        '<div class="lbl">Kamera kaynağı</div></div>'
        f'<div class="kpi"><div class="val">{zones}</div>'
        '<div class="lbl">Tanımlı bölge</div></div>'
        f'<div class="kpi"><div class="val">{config.alerts.confirm_k}/'
        f'{config.alerts.confirm_n}</div>'
        f'<div class="lbl">Zamansal doğrulama</div></div>'
        f'<div class="kpi"><div class="val">{config.alerts.cooldown_s:g} sn</div>'
        f'<div class="lbl">Tekrar bekleme</div></div></div>',
        unsafe_allow_html=True,
    )

    on, off, part = "on", "off", "part"
    behaviour = [
        ("Poz ve takip", f"{config.model.pose_weights} + ByteTrack, cihaz: {config.model.device}",
         "AÇIK", on, ""),
        ("Düşme ve yerde hareketsizlik", "Gövde açısı, kalça düşüşü, hareketsizlik süresi",
         "AÇIK", on, MEASURED["fall"]),
        ("Kavga / itişme",
         "Gevşek kural aday üretir, iskelet doğrulayıcısı karar verir · doğrulayıcı "
         + ("açık" if fight_on else "kapalı"),
         "AÇIK" if fight_on else "KURAL", on if fight_on else part, MEASURED["fight"]),
        ("Yasak bölgeye giriş", f"Ayak noktası poligon içinde · {zones} bölge",
         "AÇIK" if zones else "BÖLGE YOK", on if zones else part, MEASURED["intrusion"]),
        ("Kalabalık, ani dağılma, tırmanma", "Kişi sayısı, ortak hız ve çit hattı kuralları",
         "AÇIK", on, ""),
    ]
    objects = [
        ("Silah / kesici alet", "Bilekten el kırpıntısı → tabanca, uzun namlulu, bıçak",
         "AÇIK" if weapon_on else "KAPALI · test bekliyor", on if weapon_on else off,
         MEASURED["weapon"]),
        ("Duman / alev", "FASDD_CV ile eğitilmiş model",
         "AÇIK" if smoke_on else "KAPALI · test bekliyor", on if smoke_on else off,
         MEASURED["smoke"]),
        ("Araç girişi", f"{det.vehicle.model_weights} (COCO) · yalnızca tanımlı bölgede",
         "AÇIK", on, ""),
        ("Sahipsiz nesne",
         f"{det.unattended.model_weights} · okul saati dışında, "
         f"{det.unattended.stationary_minutes:g} dk hareketsiz",
         "AÇIK", on, ""),
    ]
    left, right = st.columns(2, gap="large")
    with left:
        _section("Davranış (iskelet tabanlı)")
        st.markdown("".join(_module_html(*m) for m in behaviour), unsafe_allow_html=True)
    with right:
        _section("Nesne (ayrı modeller)")
        st.markdown("".join(_module_html(*m) for m in objects), unsafe_allow_html=True)
        st.caption(
            "Silah ve duman/alev modülleri, okul ortamında olay düzeyindeki hedefler "
            "ölçülene kadar kapalı kalır (CLAUDE.md Bölüm 2.1). Ölçülen değerler "
            "çevrimdışı testlerden gelir; canlı olaylardan hesaplanmaz."
        )


# --------------------------------------------------------------------------
# Sayfa: Ayarlar
# --------------------------------------------------------------------------


def _render_zone_preview(uploaded_file: Any, points: list[tuple[float, float]]) -> Image.Image:
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
    else:
        image = Image.new("RGB", (640, 480), color=(19, 31, 42))
        grid = ImageDraw.Draw(image)
        for frac in (0.25, 0.5, 0.75):
            grid.line([(frac * 640, 0), (frac * 640, 480)], fill=(34, 49, 62))
            grid.line([(0, frac * 480), (640, frac * 480)], fill=(34, 49, 62))

    width, height = image.size
    pixel_points = [(x * width, y * height) for x, y in points]
    draw = ImageDraw.Draw(image)
    if len(pixel_points) >= 2:
        draw.polygon(pixel_points, outline=(255, 98, 88), width=3)
    for px, py in pixel_points:
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 98, 88))
    return image


def _save_break_times(overrides_path: str, break_times: list[str]) -> tuple[bool, str]:
    """Teneffus araliklarini overrides dosyasina yazar (schedule.break_times).

    Mevcut overrides varsa korunur; yalnizca schedule.break_times guncellenir.
    Yazmadan once her araligi dogrulamak icin ScheduleConfig semasi kullanilir."""
    try:
        ScheduleConfig(school_hours=ScheduleWindowConfig(weekdays="08:00-17:00"),
                       break_times=break_times)
    except ValidationError as exc:
        return False, f"Geçersiz teneffüs aralığı:\n{exc}"

    path = Path(overrides_path)
    existing: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = loaded
    existing.setdefault("schedule", {})
    existing["schedule"]["break_times"] = break_times
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(existing, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return True, str(path)


def _render_break_times_editor(config: Any, overrides_path: str) -> None:
    _section("Teneffüs saatleri")
    st.caption(
        "Teneffüste kalabalık toplanması ve koşuşma normaldir; bu aralıklarda ani "
        "kalabalık ve ani dağılma eşikleri yükselir. Değişiklikler ayrı bir overrides "
        "dosyasına yazılır, configs/default.yaml değişmez."
    )

    current = list(config.schedule.break_times)
    text = st.text_area(
        "Her satıra bir aralık (SS:DD-SS:DD)",
        value="\n".join(current),
        placeholder="10:00-10:15\n12:00-12:45",
        height=120,
    )
    if st.button("Teneffüs saatlerini kaydet"):
        new_times = [line.strip() for line in text.splitlines() if line.strip()]
        ok, msg = _save_break_times(overrides_path, new_times)
        if ok:
            st.success(f"Kaydedildi ({len(new_times)} aralık) → {msg}. "
                       "Sistem yeniden başlatıldığında etkinleşir.")
        else:
            st.error(msg)


def render_settings_page() -> None:
    _render_topbar("Ayarlar")
    cols = st.columns(2)
    config_path = cols[0].text_input("Config dosyası", value="configs/default.yaml")
    overrides_path = cols[1].text_input("Overrides dosyası", value="configs/overrides.yaml")

    try:
        config = load_config(config_path, overrides_path=overrides_path)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return

    _render_break_times_editor(config, overrides_path)
    st.divider()

    with st.expander("Model ayarları"):
        st.json(config.model.model_dump())
    with st.expander("Dedektör eşikleri"):
        st.json(config.detectors.model_dump())
    with st.expander("Alarm, gizlilik ve saklama"):
        st.json(
            {
                "alerts": config.alerts.model_dump(),
                "privacy": config.privacy.model_dump(),
                "retention": config.retention.model_dump(),
            }
        )

    _section("Tanımlı bölgeler")
    if config.zones:
        st.dataframe(
            [
                {
                    "Ad": zone.name,
                    "Kamera": zone.camera_id,
                    "Aktif saat": zone.active_hours,
                    "Poligon": str(zone.polygon),
                }
                for zone in config.zones
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        _empty("Tanımlı bölge yok", "<br>Aşağıdaki araçla bir bölge çizip YAML olarak ekleyin.")

    st.divider()
    _section("Yeni bölge önizleme aracı")
    st.caption(
        "Bu araç config dosyasını değiştirmez; poligonu görsel olarak önizlemenizi ve "
        "YAML olarak indirip configs/default.yaml dosyasına elle eklemenizi sağlar."
    )

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        uploaded = st.file_uploader(
            "Arka plan görüntüsü (isteğe bağlı)", type=["jpg", "jpeg", "png"]
        )
        n_points = st.number_input("Köşe sayısı", min_value=3, max_value=10, value=4, step=1)

        points: list[tuple[float, float]] = []
        point_cols = st.columns(2)
        for i in range(int(n_points)):
            x = point_cols[0].number_input(
                f"Nokta {i + 1} · x (0–1)",
                min_value=0.0,
                max_value=1.0,
                value=0.1 + 0.1 * i,
                step=0.01,
                key=f"zone_x_{i}",
            )
            y = point_cols[1].number_input(
                f"Nokta {i + 1} · y (0–1)",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.01,
                key=f"zone_y_{i}",
            )
            points.append((x, y))

        zone_name = st.text_input("Bölge adı", value="yeni_bolge")
        default_camera = config.sources[0].id if config.sources else ""
        camera_id = st.text_input("Kamera", value=default_camera)
        active_hours = st.text_input("Aktif saatler", value="always")

    with right:
        preview = _render_zone_preview(uploaded, points)
        st.image(preview, caption="Poligon önizleme")
        zone_yaml = yaml.safe_dump(
            [
                {
                    "name": zone_name,
                    "camera_id": camera_id,
                    "polygon": [[round(x, 3), round(y, 3)] for x, y in points],
                    "active_hours": active_hours,
                }
            ],
            allow_unicode=True,
            sort_keys=False,
        )
        st.code(zone_yaml, language="yaml")
        st.download_button(
            "YAML olarak indir", data=zone_yaml, file_name="yeni_bolge.yaml", mime="text/yaml"
        )


# --------------------------------------------------------------------------
# Ana giris
# --------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="SAFE SCHOOL AI · Panel", page_icon="🛡️", layout="wide")
    _inject_css()
    _ensure_session_defaults()

    up = api_is_up()
    st.sidebar.markdown(
        '<div class="brand"><i></i>SAFE SCHOOL <b>AI</b></div>'
        '<div class="brand-sub">Karar destek erken uyarı paneli.<br>'
        "Her uyarı bir olası olaydır; insan doğrulaması gerekir.</div>"
        f'<span class="conn {"on" if up else "off"}">'
        f'{"API bağlı" if up else "API bağlantısı yok"}</span>',
        unsafe_allow_html=True,
    )
    st.sidebar.write("")

    page = st.sidebar.radio("Sayfa", PAGES, label_visibility="collapsed")

    with st.sidebar.expander("Bağlantı"):
        st.session_state["api_url"] = st.text_input(
            "API adresi", value=st.session_state["api_url"]
        )
        st.session_state["api_key"] = st.text_input(
            "API anahtarı", value=st.session_state["api_key"], type="password"
        )

    if page == "Canlı":
        render_live_page()
    elif page == "Olaylar":
        render_events_page()
    elif page == "Metrikler":
        render_metrics_page()
    elif page == "Sistem":
        render_system_page()
    else:
        render_settings_page()


if __name__ == "__main__":
    main()
