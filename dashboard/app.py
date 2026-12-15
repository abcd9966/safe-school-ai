"""SAFE SCHOOL AI - Streamlit kontrol paneli.

CLAUDE.md Bolum 4: panel FastAPI uzerinden olaylara erisir, SQLite'a
dogrudan baglanmaz. Tum metinler Turkce ve sucluyici olmayan bir dille
yazilir (CLAUDE.md Bolum 3 madde 7): "Olası düşme tespit edildi — kontrol
ediniz" gibi.

Sayfalar: Canli, Olaylar, Metrikler, Ayarlar.
"""

from __future__ import annotations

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
    "112'yi arayin.",
    "Okulun kilitlenme/lockdown prosedurunu baslatin.",
    "Okul mudurunu / nobetci yoneticiyi bilgilendirin.",
    "Olay bolgesine yetkili personel yonlendirin.",
)

# --------------------------------------------------------------------------
# Tasarim sistemi (sunum destesiyle ayni palet: koyu arduvaz + teal aksan)
# --------------------------------------------------------------------------

# Onem seviyesi -> (renk, Turkce etiket). CLAUDE.md: BILGI < UYARI < KRITIK.
_SEV_COLOR = {"BILGI": "#5aa2ff", "UYARI": "#f3ab3d", "KRITIK": "#ff6258"}
_STATUS_COLOR = {
    "YENI": "#5aa2ff",
    "INCELENIYOR": "#f3ab3d",
    "DOGRULANDI": "#ff6258",
    "YANLIS_ALARM": "#64798a",
    "ZAMAN_ASIMI": "#64798a",
}

_CSS = """
<style>
:root {
  --ink:#0e1620; --panel:#16212e; --panel2:#1b2836; --line:#26333f;
  --text:#e8eef3; --muted:#93a6b4; --faint:#64798a; --accent:#37cabf;
}
/* Streamlit varsayilan kromunu sadelestir */
#MainMenu, footer, [data-testid="stToolbar"] {visibility:hidden;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:1.6rem; max-width:1300px;}
html, body, [class*="css"] {
  font-family:"Helvetica Neue", Helvetica, Arial, system-ui, sans-serif;
}
[data-testid="stSidebar"] {background:#111b25; border-right:1px solid var(--line);}

/* Ust marka seridi */
.topbar {display:flex; align-items:center; gap:.7rem; margin-bottom:1.1rem;}
.topbar .logo {font-weight:800; font-size:1.35rem; letter-spacing:-.02em;}
.topbar .logo b {color:var(--accent);}
.topbar .sub {color:var(--faint); font-size:.78rem; letter-spacing:.04em;
  border-left:1px solid var(--line); padding-left:.7rem;}

/* KPI kutulari */
.kpis {display:grid; grid-template-columns:repeat(4,1fr); gap:.8rem; margin-bottom:1.3rem;}
.kpi {background:linear-gradient(180deg,var(--panel2),var(--panel));
  border:1px solid var(--line); border-radius:12px; padding:1rem 1.1rem;
  position:relative; overflow:hidden;}
.kpi::before {content:""; position:absolute; left:0; top:0; bottom:0; width:3px;
  background:var(--accent);}
.kpi.k-crit::before {background:#ff6258;} .kpi.k-warn::before {background:#f3ab3d;}
.kpi.k-info::before {background:#5aa2ff;}
.kpi .val {font-size:2rem; font-weight:800; line-height:1; font-variant-numeric:tabular-nums;}
.kpi .lbl {color:var(--muted); font-size:.74rem; letter-spacing:.12em;
  text-transform:uppercase; margin-top:.5rem;}

/* Chip'ler */
.chip {display:inline-flex; align-items:center; gap:.4rem; font-size:.72rem;
  font-weight:700; letter-spacing:.06em; padding:.2rem .6rem; border-radius:999px;
  border:1px solid currentColor;}
.chip::before {content:""; width:6px; height:6px; border-radius:50%; background:currentColor;}

/* Olay karti basligi */
.evt {background:var(--panel); border:1px solid var(--line);
  border-left:4px solid var(--accent); border-radius:10px;
  padding:.8rem 1rem; margin-bottom:.2rem;}
.evt .head {display:flex; align-items:center; gap:.7rem; flex-wrap:wrap;}
.evt .eid {font-family:ui-monospace,Menlo,Consolas,monospace; color:var(--faint); font-size:.85rem;}
.evt .etype {font-weight:800; font-size:1.05rem; letter-spacing:-.01em;}
.evt .etime {margin-left:auto; color:var(--faint); font-size:.78rem;
  font-variant-numeric:tabular-nums;}
.evt .meta {color:var(--muted); font-size:.85rem; margin-top:.45rem;}
.evt.crit {border-left-color:#ff6258;
  background:linear-gradient(90deg,rgba(255,98,88,.08),var(--panel) 40%);}
.evt.warn {border-left-color:#f3ab3d;}
.evt.info {border-left-color:#5aa2ff;}

/* Canli akis cercevesi */
.livewrap {border:1px solid var(--line); border-radius:12px; overflow:hidden;
  background:#0a1118; box-shadow:0 8px 30px rgba(0,0,0,.35);}
.livewrap img {display:block; width:100%;}
.live-off {border:1px dashed var(--line); border-radius:12px; padding:2.5rem;
  text-align:center; color:var(--muted); background:var(--panel);}

/* Butonlar */
.stButton > button {border-radius:8px; border:1px solid var(--line); font-weight:600;}
h1,h2,h3 {letter-spacing:-.01em;}
</style>
"""


def _inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _chip(text: str, color: str) -> str:
    return f'<span class="chip" style="color:{color}">{text}</span>'


def _sev_class(severity: str) -> str:
    return {"KRITIK": "crit", "UYARI": "warn", "BILGI": "info"}.get(severity, "info")


def _render_topbar(subtitle: str) -> None:
    st.markdown(
        f'<div class="topbar"><span class="logo">SAFE SCHOOL <b>AI</b></span>'
        f'<span class="sub">{subtitle}</span></div>',
        unsafe_allow_html=True,
    )


def _render_kpis(events: list[dict]) -> None:
    """Aktif (henuz kesinlesmemis) olaylari onem seviyesine gore ozetler."""
    active = [e for e in events if e["status"] in ("YENI", "INCELENIYOR")]
    crit = sum(1 for e in active if e["severity"] == "KRITIK")
    warn = sum(1 for e in active if e["severity"] == "UYARI")
    new = sum(1 for e in events if e["status"] == "YENI")
    tiles = [
        ("k-crit", crit, "Kritik — aktif"),
        ("k-warn", warn, "Uyari — aktif"),
        ("k-info", new, "Yeni — bekliyor"),
        ("", len(events), "Toplam olay"),
    ]
    cells = "".join(
        f'<div class="kpi {cls}"><div class="val">{val}</div>'
        f'<div class="lbl">{lbl}</div></div>'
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


def api_list_events(**params: Any) -> list[dict] | None:
    query = {k: v for k, v in params.items() if v}
    try:
        with _client() as client:
            response = client.get("/events", params=query)
    except httpx.ConnectError:
        st.error(f"API'ye baglanilamadi: {st.session_state['api_url']}")
        return None

    if response.status_code == 401:
        st.error("API anahtari gecersiz veya eksik. Soldaki panelden girin.")
        return None
    response.raise_for_status()
    return response.json()


def api_update_status(event_id: int, new_status: str) -> tuple[bool, str]:
    try:
        with _client() as client:
            response = client.patch(f"/events/{event_id}/status", json={"status": new_status})
    except httpx.ConnectError:
        return False, f"API'ye baglanilamadi: {st.session_state['api_url']}"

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
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _events_to_table(events: list[dict]) -> list[dict]:
    return [
        {
            "ID": e["id"],
            "Tur": e["event_type"],
            "Onem": e["severity"],
            "Durum": e["status"],
            "Kamera": e["camera_id"],
            "Skor": round(e["score"], 2),
            "Olusturulma": _format_timestamp(e["created_at"]),
        }
        for e in events
    ]


def _render_emergency_checklist(event: dict) -> None:
    st.error(
        f"KRITIK olay #{event['id']} ({event['event_type']}) DOGRULANDI olarak "
        "isaretlendi. Acil durum kontrol listesini takip edin:"
    )
    for item in EMERGENCY_CHECKLIST:
        st.checkbox(item, key=f"checklist_{event['id']}_{item}")
    st.caption("Bu liste yalnizca bilgilendirme amaclidir; sistem otomatik arama yapmaz.")


# --------------------------------------------------------------------------
# Sayfa: Canli
# --------------------------------------------------------------------------


def render_live_page() -> None:
    _render_topbar("Canli izleme — karar destek")
    events = api_list_events()
    if events is not None:
        _render_kpis(events)

    left, right = st.columns([2, 1], gap="large")

    with left:
        st.markdown("##### Canli kamera akisi")
        stream_url = st.text_input(
            "MJPEG akis adresi",
            value=st.session_state.get(
                "stream_url", os.environ.get("SAFESCHOOL_STREAM_URL", "")
            ),
            placeholder="http://localhost:8090/stream",
            label_visibility="collapsed",
            help="run_pipeline.py --stream-port 8090 ile baslatilan isaretli akis",
        )
        st.session_state["stream_url"] = stream_url
        if stream_url:
            st.markdown(
                f'<div class="livewrap"><img src="{stream_url}"></div>',
                unsafe_allow_html=True,
            )
            st.caption("Isaretli canli akis: iskelet, kutu ve olay bandi (pipeline surecinden).")
        else:
            st.markdown(
                '<div class="live-off">Canli akis baglı degil.<br>'
                "Pipeline'i yayin moduyla baslatin:<br>"
                "<code>run_pipeline.py --source rtsp://... --db events.db --stream-port 8090</code>"
                "<br>sonra adresi yukariya girin.</div>",
                unsafe_allow_html=True,
            )

    with right:
        st.markdown("##### Son olaylar")
        auto_refresh = st.checkbox("3 sn'de bir yenile", value=False)
        if events:
            for event in events[:8]:
                sev = event["severity"]
                st.markdown(
                    f'<div class="evt {_sev_class(sev)}"><div class="head">'
                    f'<span class="eid">#{event["id"]}</span>'
                    f'<span class="etype">{event["event_type"]}</span>'
                    f'{_chip(sev, _SEV_COLOR.get(sev, "#5aa2ff"))}'
                    f'<span class="etime">{_format_timestamp(event["created_at"])[11:]}</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
        elif events is not None:
            st.info("Henuz kayitli olay yok.")

    if auto_refresh:
        time.sleep(3)
        st.rerun()


# --------------------------------------------------------------------------
# Sayfa: Olaylar
# --------------------------------------------------------------------------


def _apply_status_change(event: dict, new_status: str) -> None:
    ok, error = api_update_status(event["id"], new_status)
    if not ok:
        st.error(f"Durum guncellenemedi: {error}")
        return

    st.success(f"#{event['id']} -> {new_status}")
    if new_status == EventStatus.CONFIRMED.value and event["severity"] == Severity.CRITICAL.value:
        st.session_state["just_confirmed_critical"] = event["id"]
    st.rerun()


def _event_header_html(event: dict) -> str:
    sev = event["severity"]
    status = event["status"]
    zone = event.get("zone_name") or "-"
    return (
        f'<div class="evt {_sev_class(sev)}"><div class="head">'
        f'<span class="eid">#{event["id"]}</span>'
        f'<span class="etype">{event["event_type"]}</span>'
        f'{_chip(sev, _SEV_COLOR.get(sev, "#5aa2ff"))}'
        f'{_chip(status, _STATUS_COLOR.get(status, "#64798a"))}'
        f'<span class="etime">{_format_timestamp(event["created_at"])}</span>'
        f'</div><div class="meta">Kamera: {event["camera_id"]} &nbsp;·&nbsp; '
        f'Bolge: {zone} &nbsp;·&nbsp; Skor: {event["score"]:.2f} &nbsp;·&nbsp; '
        f'Track: {event["track_ids"]}</div></div>'
    )


def _render_status_actions(event: dict, key_prefix: str) -> None:
    current_status = event["status"]
    cols = st.columns([1, 1, 4])
    if current_status == EventStatus.NEW.value:
        if cols[0].button("Inceleniyor", key=f"{key_prefix}_review_{event['id']}"):
            _apply_status_change(event, EventStatus.UNDER_REVIEW.value)
    elif current_status == EventStatus.UNDER_REVIEW.value:
        if cols[0].button("Dogrulandi", key=f"{key_prefix}_confirm_{event['id']}", type="primary"):
            _apply_status_change(event, EventStatus.CONFIRMED.value)
        if cols[1].button("Yanlis Alarm", key=f"{key_prefix}_false_{event['id']}"):
            _apply_status_change(event, EventStatus.FALSE_ALARM.value)
    else:
        st.caption("Durum kesinlesti — baska islem yok.")

    if st.session_state.get("just_confirmed_critical") == event["id"]:
        _render_emergency_checklist(event)


def _render_event_card(event: dict) -> None:
    st.markdown(_event_header_html(event), unsafe_allow_html=True)
    with st.expander("Detay ve islemler"):
        snapshot = api_get_snapshot_bytes(event["id"])
        if snapshot:
            st.image(snapshot, caption="Olay goruntusu", width=320)
        else:
            st.caption("Bu olay icin kayitli goruntu yok.")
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
    status = event["status"]

    st.markdown(
        f'<div class="evt crit"><div class="head">'
        f'<span class="eid">#{event["id"]}</span>'
        f'<span class="etype">⚠ SILAH UYARISI — {label}</span>'
        f'{_chip("KRITIK", _SEV_COLOR["KRITIK"])}'
        f'{_chip(status, _STATUS_COLOR.get(status, "#64798a"))}'
        f'<span class="etime">{_format_timestamp(event["created_at"])}</span>'
        f'</div><div class="meta">Kamera: {event["camera_id"]} &nbsp;·&nbsp; '
        f'Guven: {event["score"]:.2f} &nbsp;·&nbsp; '
        f'Operator birkac saniyede karar vermeli — el bolgesi ve tam kare asagida.</div></div>',
        unsafe_allow_html=True,
    )

    snapshot = api_get_snapshot_bytes(event["id"])
    if snapshot:
        cols = st.columns(2)
        hand_crop = _crop_from_snapshot(snapshot, details)
        with cols[0]:
            if hand_crop is not None:
                st.image(hand_crop, caption="El bolgesi kirpintisi")
            else:
                st.caption("El kirpintisi konumu kayitli degil.")
        with cols[1]:
            st.image(snapshot, caption="Tam kare")
    else:
        st.caption("Bu olay icin kayitli goruntu yok.")

    _render_status_actions(event, "weapon")


def render_events_page() -> None:
    _render_topbar("Olay akisi — dogrulama ve durum yonetimi")

    cols = st.columns(4)
    event_type = cols[0].selectbox("Tur", ["Tumu", *EVENT_TYPES])
    severity = cols[1].selectbox("Onem", ["Tumu", *SEVERITIES])
    status_filter = cols[2].selectbox("Durum", ["Tumu", *STATUSES])
    camera_id = cols[3].text_input("Kamera ID", value="")

    events = api_list_events(
        event_type=None if event_type == "Tumu" else event_type,
        severity=None if severity == "Tumu" else severity,
        status=None if status_filter == "Tumu" else status_filter,
        camera_id=camera_id or None,
    )
    if events is None:
        return
    _render_kpis(events)
    if not events:
        st.info("Filtreye uyan olay yok.")
        return

    for event in events:
        if event["event_type"] == EventType.WEAPON.value:
            _render_weapon_card(event)
        else:
            _render_event_card(event)


# --------------------------------------------------------------------------
# Sayfa: Metrikler
# --------------------------------------------------------------------------


def render_metrics_page() -> None:
    _render_topbar("Metrikler — olay dagilimi ve dogrulama kalitesi")
    events = api_list_events()
    if events is None:
        return
    _render_kpis(events)
    if not events:
        st.info("Henuz kayitli olay yok.")
        return

    import pandas as pd

    st.subheader("Ture gore olay sayisi")
    type_counts: dict[str, int] = {}
    for e in events:
        type_counts[e["event_type"]] = type_counts.get(e["event_type"], 0) + 1
    st.bar_chart(pd.Series(type_counts, name="adet"))

    st.subheader("Durum dagilimi")
    status_counts: dict[str, int] = {}
    for e in events:
        status_counts[e["status"]] = status_counts.get(e["status"], 0) + 1
    st.bar_chart(pd.Series(status_counts, name="adet"))

    reviewed_statuses = (EventStatus.CONFIRMED.value, EventStatus.FALSE_ALARM.value)
    reviewed = [e for e in events if e["status"] in reviewed_statuses]
    false_alarms = [e for e in reviewed if e["status"] == EventStatus.FALSE_ALARM.value]
    if reviewed:
        rate = len(false_alarms) / len(reviewed)
        st.metric("Yanlis alarm orani (degerlendirilmis olaylar icinde)", f"{rate:.0%}")
    else:
        st.info("Henuz degerlendirilmis (Dogrulandi / Yanlis Alarm) bir olay yok.")


# --------------------------------------------------------------------------
# Sayfa: Ayarlar
# --------------------------------------------------------------------------


def _render_zone_preview(uploaded_file: Any, points: list[tuple[float, float]]) -> Image.Image:
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
    else:
        image = Image.new("RGB", (640, 480), color=(230, 230, 230))
        grid = ImageDraw.Draw(image)
        for frac in (0.25, 0.5, 0.75):
            grid.line([(frac * 640, 0), (frac * 640, 480)], fill=(200, 200, 200))
            grid.line([(0, frac * 480), (640, frac * 480)], fill=(200, 200, 200))

    width, height = image.size
    pixel_points = [(x * width, y * height) for x, y in points]
    draw = ImageDraw.Draw(image)
    if len(pixel_points) >= 2:
        draw.polygon(pixel_points, outline=(220, 30, 30), width=3)
    for px, py in pixel_points:
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(220, 30, 30))
    return image


def _save_break_times(overrides_path: str, break_times: list[str]) -> tuple[bool, str]:
    """Teneffus araliklarini overrides dosyasina yazar (schedule.break_times).

    Mevcut overrides varsa korunur; yalnizca schedule.break_times guncellenir.
    Yazmadan once her araligi dogrulamak icin ScheduleConfig semasi kullanilir."""
    try:
        ScheduleConfig(school_hours=ScheduleWindowConfig(weekdays="08:00-17:00"),
                       break_times=break_times)
    except ValidationError as exc:
        return False, f"Gecersiz teneffus araligi:\n{exc}"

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
    st.subheader("Teneffus saatleri")
    st.caption(
        "Teneffus araliklarinda kalabalik toplanmasi ve kosusma normaldir; bu "
        "pencerelerde CROWD ve PANIC dedektorleri esigi yukseltir (yanlis alarmi "
        "azaltir). Degisiklikler ayri bir overrides dosyasina yazilir; "
        "configs/default.yaml el degmeden kalir."
    )

    current = list(config.schedule.break_times)
    text = st.text_area(
        "Her satira bir aralik (HH:MM-HH:MM)",
        value="\n".join(current),
        placeholder="10:00-10:15\n12:00-12:45",
        height=120,
    )
    if st.button("Teneffus saatlerini kaydet"):
        new_times = [line.strip() for line in text.splitlines() if line.strip()]
        ok, msg = _save_break_times(overrides_path, new_times)
        if ok:
            st.success(f"Kaydedildi ({len(new_times)} aralik) -> {msg}. "
                       "Pipeline yeniden baslatildiginda etkinlesir.")
        else:
            st.error(msg)


def render_settings_page() -> None:
    _render_topbar("Ayarlar — teneffus saatleri, bolgeler, esikler")
    cols = st.columns(2)
    config_path = cols[0].text_input("Config dosyasi", value="configs/default.yaml")
    overrides_path = cols[1].text_input("Overrides dosyasi", value="configs/overrides.yaml")

    try:
        config = load_config(config_path, overrides_path=overrides_path)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return

    _render_break_times_editor(config, overrides_path)
    st.markdown("---")

    st.subheader("Model")
    st.json(config.model.model_dump())

    st.subheader("Dedektor esikleri")
    st.json(config.detectors.model_dump())

    st.subheader("Alarm / gizlilik / saklama")
    st.json(
        {
            "alerts": config.alerts.model_dump(),
            "privacy": config.privacy.model_dump(),
            "retention": config.retention.model_dump(),
        }
    )

    st.subheader("Tanimli bolgeler")
    if config.zones:
        st.dataframe(
            [
                {
                    "ad": zone.name,
                    "kamera": zone.camera_id,
                    "aktif_saat": zone.active_hours,
                    "poligon": zone.polygon,
                }
                for zone in config.zones
            ],
            hide_index=True,
        )
    else:
        st.info("Tanimli bolge yok.")

    st.markdown("---")
    st.subheader("Yeni bolge onizleme araci")
    st.caption(
        "Bu arac mevcut config dosyasini degistirmez; poligonu gorsel olarak "
        "onizlemenizi ve YAML olarak indirip configs/default.yaml'a elle "
        "eklemenizi saglar."
    )

    uploaded = st.file_uploader("Arka plan goruntusu (istege bagli)", type=["jpg", "jpeg", "png"])
    n_points = st.number_input("Kose sayisi", min_value=3, max_value=10, value=4, step=1)

    points: list[tuple[float, float]] = []
    point_cols = st.columns(2)
    for i in range(int(n_points)):
        x = point_cols[0].number_input(
            f"Nokta {i + 1} - x (0-1)",
            min_value=0.0,
            max_value=1.0,
            value=0.1 + 0.1 * i,
            step=0.01,
            key=f"zone_x_{i}",
        )
        y = point_cols[1].number_input(
            f"Nokta {i + 1} - y (0-1)",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.01,
            key=f"zone_y_{i}",
        )
        points.append((x, y))

    zone_name = st.text_input("Bolge adi", value="yeni_bolge")
    default_camera = config.sources[0].id if config.sources else ""
    camera_id = st.text_input("Kamera ID", value=default_camera)
    active_hours = st.text_input("Aktif saatler", value="always")

    preview = _render_zone_preview(uploaded, points)
    st.image(preview, caption="Poligon onizleme")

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
    st.set_page_config(page_title="SAFE SCHOOL AI", page_icon="🛡️", layout="wide")
    _inject_css()
    _ensure_session_defaults()

    st.sidebar.markdown(
        '<div style="font-weight:800;font-size:1.25rem;letter-spacing:-.02em">'
        'SAFE SCHOOL <span style="color:#37cabf">AI</span></div>'
        '<div style="color:#64798a;font-size:.76rem;margin:.3rem 0 1rem">'
        "Karar destek erken uyari paneli<br>insan dogrulamasi gerektirir</div>",
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Sayfa", ["Canli", "Olaylar", "Metrikler", "Ayarlar"], label_visibility="collapsed"
    )

    with st.sidebar.expander("Baglanti"):
        st.session_state["api_url"] = st.text_input(
            "API Adresi", value=st.session_state["api_url"]
        )
        st.session_state["api_key"] = st.text_input(
            "API Anahtari", value=st.session_state["api_key"], type="password"
        )
    if page == "Canli":
        render_live_page()
    elif page == "Olaylar":
        render_events_page()
    elif page == "Metrikler":
        render_metrics_page()
    else:
        render_settings_page()


if __name__ == "__main__":
    main()
