/* SafeSchool AI · Operatör Konsolu
 *
 * Derleme adımı ve harici bağımlılık yok; tamamen yerel çalışır (CLAUDE.md Bölüm 3 m.6).
 * Veri kaynakları: REST (/events, /runtime, /health/ready, /system, /metrics),
 * canlı uyarılar için outbox WebSocket'i (/ws/alerts) ve kamera başına MJPEG akışı.
 *
 * Kurallar: sistem hiçbir olayı kendi başına doğrulamaz; 112 kontrol listesi yalnızca
 * operatör DOGRULANDI dedikten sonra hatırlatma olarak gösterilir, arama yapılmaz.
 * Metinler suçlayıcı ifade içermez ("Olası … tespit edildi — kontrol ediniz").
 */
"use strict";
(() => {
  // ------------------------------------------------------------------ sabitler
  const BASE = location.pathname.replace(/\/console(\/.*)?$/, "");
  const WS_BASE = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + BASE;
  // Arayuz dili: Ayarlar'da secilir; secilmediyse tarayici dili (tr* -> Turkce, digerleri Ingilizce).
  const LANG = localStorage.getItem("ss.lang") || ((navigator.language || "").toLowerCase().startsWith("tr") ? "tr" : "en");
  const L = (tr, en) => (LANG === "en" ? en : tr);
  const LOC = L("tr-TR", "en-GB");
  document.documentElement.lang = LANG;

  const TYPE = L({
    INTRUSION: "Yasak bölgeye giriş", FALL: "Düşme", IMMOBILE: "Yerde hareketsiz kalma",
    FIGHT: "Kavga / itişme", CROWD: "Ani kalabalık", WEAPON: "Silah / kesici alet",
    VEHICLE: "Araç girişi", CLIMB: "Duvar / çit tırmanma", PANIC: "Ani dağılma",
    UNATTENDED: "Sahipsiz nesne", SMOKE_FIRE: "Duman / alev",
  }, {
    INTRUSION: "Restricted zone entry", FALL: "Fall", IMMOBILE: "Lying still after a fall",
    FIGHT: "Fight / shoving", CROWD: "Sudden crowd", WEAPON: "Weapon / knife",
    VEHICLE: "Vehicle entry", CLIMB: "Wall / fence climbing", PANIC: "Sudden scattering",
    UNATTENDED: "Unattended object", SMOKE_FIRE: "Smoke / fire",
  });
  const PHRASE = L({
    INTRUSION: "Olası yasak bölgeye giriş", FALL: "Olası düşme", IMMOBILE: "Olası yerde hareketsiz kalma",
    FIGHT: "Olası kavga / itişme", CROWD: "Olası ani kalabalık", WEAPON: "Olası silah / kesici alet",
    VEHICLE: "Olası araç girişi", CLIMB: "Olası duvar / çit tırmanma", PANIC: "Olası ani dağılma",
    UNATTENDED: "Olası sahipsiz nesne", SMOKE_FIRE: "Olası duman / alev",
  }, {
    INTRUSION: "Possible restricted zone entry", FALL: "Possible fall", IMMOBILE: "Possible person lying still",
    FIGHT: "Possible fight / shoving", CROWD: "Possible sudden crowd", WEAPON: "Possible weapon / knife",
    VEHICLE: "Possible vehicle entry", CLIMB: "Possible wall / fence climbing", PANIC: "Possible sudden scattering",
    UNATTENDED: "Possible unattended object", SMOKE_FIRE: "Possible smoke / fire",
  });
  const SEV = {
    BILGI: { l: L("BİLGİ", "INFO"), c: "var(--info)", r: 0 },
    UYARI: { l: L("UYARI", "WARNING"), c: "var(--warn)", r: 1 },
    KRITIK: { l: L("KRİTİK", "CRITICAL"), c: "var(--crit)", r: 2 },
  };
  const STATUS = L({
    YENI: "Yeni", INCELENIYOR: "İnceleniyor", DOGRULANDI: "Doğrulandı",
    YANLIS_ALARM: "Yanlış alarm", ZAMAN_ASIMI: "Zaman aşımı",
  }, {
    YENI: "New", INCELENIYOR: "In review", DOGRULANDI: "Confirmed",
    YANLIS_ALARM: "False alarm", ZAMAN_ASIMI: "Timed out",
  });
  const STATUS_COLOR = {
    YENI: "var(--info)", INCELENIYOR: "var(--warn)", DOGRULANDI: "var(--crit)",
    YANLIS_ALARM: "var(--closed)", ZAMAN_ASIMI: "#46536a",
  };
  const OPEN = new Set(["YENI", "INCELENIYOR"]);
  const CLOSED = new Set(["DOGRULANDI", "YANLIS_ALARM", "ZAMAN_ASIMI"]);
  const CHECKLIST = L({
    full: [
      "112'yi arayın.",
      "Okulun kilitlenme (lockdown) prosedürünü başlatın.",
      "Okul müdürünü / nöbetçi yöneticiyi bilgilendirin.",
      "Olay bölgesine yetkili personel yönlendirin.",
    ],
    care: [
      "Olay bölgesine yetkili personel yönlendirin.",
      "Gerekiyorsa 112'yi arayın (sağlık desteği).",
      "Okul müdürünü / nöbetçi yöneticiyi bilgilendirin.",
    ],
    info: [
      "Olay bölgesine yetkili personel yönlendirin.",
      "Gerekiyorsa okul müdürünü / nöbetçi yöneticiyi bilgilendirin.",
    ],
  }, {
    full: [
      "Call emergency services (112).",
      "Start the school's lockdown procedure.",
      "Inform the principal / duty manager.",
      "Send authorised staff to the area.",
    ],
    care: [
      "Send authorised staff to the area.",
      "Call emergency services (112) if needed (medical help).",
      "Inform the principal / duty manager.",
    ],
    info: [
      "Send authorised staff to the area.",
      "Inform the principal / duty manager if needed.",
    ],
  });
  const DETAIL = {
    dwell_s: [L("Bölgede kalma süresi", "Time in zone"), "s"],
    duration_s: [L("Olay süresi", "Event duration"), "s"],
    sustained_duration_s: [L("Kesintisiz süre", "Sustained for"), "s"],
    immobile_s: [L("Hareketsiz kalma süresi", "Time without movement"), "s"],
    verifier_prob: [L("İskelet doğrulayıcı güveni", "Skeleton verifier confidence"), "p"],
    people: [L("Bölgedeki kişi sayısı", "People in zone"), "n"],
    effective_min_people: [L("Uyarı eşiği (kişi)", "Alert threshold (people)"), "n"],
    confidence: [L("Model güveni", "Model confidence"), "p"],
    conf: [L("Model güveni", "Model confidence"), "p"],
    torso_angle_deg: [L("Gövde açısı", "Torso angle"), "deg"],
    stationary_s: [L("Hareketsiz kalma süresi", "Time without movement"), "s"],
    speed_ratio: [L("Hız artışı", "Speed increase"), "x"],
    label: [L("Sınıf", "Class"), "t"],
  };
  const HIDDEN_DETAIL = new Set(["min_people_in_window", "bbox", "crop_bbox", "box", "keypoints"]);
  const AUDIT = {
    goruntuleme: L("Olay görüntülendi", "Event viewed"),
    goruntu_disa_aktarma: L("Olay görüntüsü açıldı", "Event image opened"),
  };

  const ICON = {
    live: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="2.5" y="5" width="14" height="14" rx="2.5"/><path d="m16.5 10 5-3v10l-5-3"/></svg>',
    list: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3 4 6v6c0 4.5 3.3 7.8 8 9 4.7-1.2 8-4.5 8-9V6Z"/><path d="m8.5 12 2.5 2.5 4.5-5"/></svg>',
    chart: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
    server: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3.5" width="18" height="7" rx="2"/><rect x="3" y="13.5" width="18" height="7" rx="2"/><path d="M7 7h.01M7 17h.01"/></svg>',
    gear: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1Z"/></svg>',
    logout: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/></svg>',
    cam: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7h3l2-3h8l2 3h3v12H3Z"/><circle cx="12" cy="13" r="4"/><path d="m3 3 18 18"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 5 5 9-10"/></svg>',
    x: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 6 6 18M6 6l12 12"/></svg>',
    eye: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/></svg>',
    alert: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0ZM12 9v4M12 17h.01"/></svg>',
    inbox: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-6l-2 3h-4l-2-3H2"/><path d="M5.5 5h13L22 12v6a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-6Z"/></svg>',
    zoom: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3M11 8v6M8 11h6"/></svg>',
  };

  // ------------------------------------------------------------------ durum
  const S = {
    key: sessionStorage.getItem("ss.key") || "",
    me: null,
    events: new Map(),
    system: null,
    runtime: [],
    ready: null,
    metrics: null,
    wsState: "off",
    lastOutbox: 0,
    startedAt: Date.now() / 1000,
    page: "canli",
    selected: null,
    filters: { tab: "bekleyen", type: "", sev: "", cam: "", range: "all", q: "" },
    reportRange: "7d",
    viewed: new Set(),
    audit: new Map(),
    snaps: new Map(),
    sound: localStorage.getItem("ss.sound") !== "0",
    audio: null,
    timers: [],
    ws: null,
    backoff: 1000,
    tiles: new Map(),
    lastCreatedByCam: new Map(),
    loading: new Set(),
    animated: new Set(),
    detailSig: "",
  };

  // ------------------------------------------------------------------ yardımcılar
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v, d = 1) => Number(v).toLocaleString(LOC, { maximumFractionDigits: d, minimumFractionDigits: 0 });
  const pct = (v, d = 1) => L("%" + num(v * 100, d), num(v * 100, d) + "%");
  const secs = (v) => (v == null ? "—" : num(v, 1) + L(" sn", " s"));
  const ms = (v) => (v == null ? "—" : num(v, 0) + " ms");
  const now = () => Date.now() / 1000;
  const typeLabel = (t) => TYPE[t] || t;
  const phrase = (t) => (PHRASE[t] || L("Olası olay", "Possible event")) + L(" tespit edildi — kontrol ediniz", " detected — please check");
  const sevOf = (s) => SEV[s] || SEV.KRITIK;
  function fmtTime(ts) {
    return new Date(ts * 1000).toLocaleTimeString(LOC, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  function fmtDate(ts) {
    const d = new Date(ts * 1000);
    return d.toLocaleDateString(LOC, { day: "2-digit", month: "2-digit", year: "numeric" }) + " " + fmtTime(ts);
  }
  function ago(ts) {
    const s = Math.max(0, now() - ts);
    if (s < 45) return L("az önce", "just now");
    if (s < 3600) return Math.round(s / 60) + L(" dk önce", " min ago");
    if (s < 86400) return Math.round(s / 3600) + L(" sa önce", " h ago");
    return Math.round(s / 86400) + L(" gün önce", " d ago");
  }
  const sevChip = (s) => `<span class="chip sev-${esc(s)}"><span class="dot" style="background:currentColor"></span>${esc(sevOf(s).l)}</span>`;
  const stChip = (s) => `<span class="chip st-${esc(s)}">${esc(STATUS[s] || s)}</span>`;

  class ApiError extends Error {
    constructor(status, detail) { super(detail || `HTTP ${status}`); this.status = status; }
  }
  async function api(path, opts = {}) {
    const headers = { "X-API-Key": S.key, ...(opts.headers || {}) };
    if (opts.json !== undefined) headers["Content-Type"] = "application/json";
    const res = await fetch(BASE + path, {
      method: opts.method || "GET", headers,
      body: opts.json !== undefined ? JSON.stringify(opts.json) : undefined,
      cache: "no-store",
    });
    if (res.status === 401 && path !== "/users/me") { logout(L("Oturum geçersiz; yeniden giriş yapın.", "Session expired; please sign in again.")); throw new ApiError(401); }
    if (!res.ok) {
      let detail = "";
      try { detail = (await res.json()).detail; } catch { /* yanıt JSON değil */ }
      throw new ApiError(res.status, detail);
    }
    return res;
  }
  const getJson = async (path) => (await api(path)).json();

  // ------------------------------------------------------------------ olay deposu
  function upsertEvent(ev) {
    const prev = S.events.get(ev.id);
    S.events.set(ev.id, ev);
    return prev;
  }
  const allEvents = () => [...S.events.values()];
  const openEvents = () => allEvents().filter((e) => OPEN.has(e.status));
  function sortOpen(list) {
    return list.sort((a, b) => (sevOf(b.severity).r - sevOf(a.severity).r)
      || ((a.status === "YENI" ? 0 : 1) - (b.status === "YENI" ? 0 : 1))
      || (b.created_at - a.created_at));
  }

  // ------------------------------------------------------------------ ses / bildirim
  function ensureAudio() {
    if (!S.audio) {
      try { S.audio = new (window.AudioContext || window.webkitAudioContext)(); } catch { S.audio = null; }
    }
    if (S.audio && S.audio.state === "suspended") S.audio.resume();
  }
  function beep(severity) {
    if (!S.sound || severity === "BILGI") return;
    ensureAudio();
    const ctx = S.audio;
    if (!ctx) return;
    const seq = severity === "KRITIK" ? [880, 660, 880, 660, 880] : [740, 560];
    let t = ctx.currentTime + 0.02;
    for (const f of seq) {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = "sine";
      o.frequency.value = f;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(0.16, t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
      o.connect(g).connect(ctx.destination);
      o.start(t);
      o.stop(t + 0.22);
      t += 0.24;
    }
  }
  function toast({ title, body = "", color = "var(--accent)", action = null, timeout = 7000 }) {
    const root = $("#toasts");
    const el = document.createElement("div");
    el.className = "toast";
    el.style.setProperty("--c", color);
    el.innerHTML = `<div class="bar"></div><div><div class="t">${esc(title)}</div>${body ? `<div class="m">${esc(body)}</div>` : ""}</div>
      <div class="row">${action ? `<button class="btn" data-act>${esc(action.label)}</button>` : ""}
      <button class="btn ghost" data-close aria-label="${L("Kapat", "Close")}" style="width:32px;padding:0">${ICON.x}</button></div>`;
    const close = () => { el.classList.add("out"); setTimeout(() => el.remove(), 300); };
    el.querySelector("[data-close]").onclick = close;
    if (action) el.querySelector("[data-act]").onclick = () => { action.run(); close(); };
    root.prepend(el);
    while (root.children.length > 3) root.lastElementChild.remove();  // en fazla 3 bildirim
    if (timeout) setTimeout(close, timeout);
    return el;
  }
  // Aynı kamera + tür için kısa sürede gelen uyarılar tek bildirimde sayılır.
  const toastGroups = new Map();
  function notifyNew(ev) {
    const sev = sevOf(ev.severity);
    S.lastCreatedByCam.set(ev.camera_id, ev);
    const gk = `${ev.camera_id}|${ev.event_type}`;
    const g = toastGroups.get(gk);
    if (g && g.el.isConnected && now() - g.at < 60) {
      g.n += 1; g.at = now(); g.id = ev.id;
      g.el.querySelector(".t").innerHTML = `${esc(phrase(ev.event_type))}<span class="count">×${g.n}</span>`;
      g.el.querySelector(".m").textContent = `${sev.l} · ${ev.camera_id} · ${L("son", "last")} ${fmtTime(ev.created_at)}`;
      if (sevOf(ev.severity).r > g.r) { g.r = sev.r; g.el.style.setProperty("--c", sev.c); beep(ev.severity); }
      return;
    }
    beep(ev.severity);
    const el = toast({
      title: phrase(ev.event_type),
      body: `${sev.l} · ${ev.camera_id}${ev.zone_name ? " · " + ev.zone_name : ""} · ${fmtTime(ev.created_at)}`,
      color: sev.c,
      action: { label: L("İncele", "Review"), run: () => { location.hash = `#/olaylar/${toastGroups.get(gk)?.id ?? ev.id}`; } },
      timeout: ev.severity === "KRITIK" ? 0 : 12000,
    });
    toastGroups.set(gk, { el, n: 1, at: now(), id: ev.id, r: sev.r });
  }
  function updateTitle() {
    const n = openEvents().filter((e) => e.status === "YENI").length;
    document.title = (n ? `(${n}) ` : "") + L("SafeSchool AI · Operatör Konsolu", "SafeSchool AI · Operator Console");
    const b = $("#nav-badge");
    if (b) { b.textContent = n > 99 ? "99+" : String(n); b.classList.toggle("hidden", !n); }
  }

  // ------------------------------------------------------------------ WebSocket
  function connectWs() {
    if (!S.key) return;
    const q = new URLSearchParams({ api_key: S.key });
    if (S.lastOutbox) q.set("after", String(S.lastOutbox));
    let ws;
    try { ws = new WebSocket(`${WS_BASE}/ws/alerts?${q}`); } catch { scheduleWs(); return; }
    S.ws = ws;
    ws.onopen = () => { S.wsState = "on"; S.backoff = 1000; renderConn(); };
    ws.onmessage = (msg) => {
      let data;
      try { data = JSON.parse(msg.data); } catch { return; }
      const { message_type: type, outbox_id: oid, ...ev } = data;
      if (oid) S.lastOutbox = Math.max(S.lastOutbox, oid);
      if (!ev || ev.id == null) return;
      const prev = upsertEvent(ev);
      if (type === "event.created" && !prev && ev.created_at >= S.startedAt - 30) notifyNew(ev);
      if (S.selected === ev.id) S.audit.delete(ev.id);
      refresh();
    };
    ws.onclose = (e) => {
      if (S.ws !== ws) return;
      S.ws = null;
      if (e.code === 1008) { logout(L("API anahtarı geçersiz.", "Invalid API key.")); return; }
      S.wsState = "part";
      renderConn();
      scheduleWs();
    };
  }
  function scheduleWs() {
    const t = setTimeout(connectWs, S.backoff);
    S.timers.push(t);
    S.backoff = Math.min(S.backoff * 2, 15000);
  }

  // ------------------------------------------------------------------ veri yükleme
  async function loadEvents() {
    const list = await getJson("/events");
    const seen = new Set();
    for (const ev of list) { upsertEvent(ev); seen.add(ev.id); }
    for (const id of [...S.events.keys()]) if (!seen.has(id)) S.events.delete(id);
  }
  async function loadRuntime() { S.runtime = await getJson("/runtime"); }
  async function loadReady() {
    try {
      const res = await fetch(BASE + "/health/ready", { cache: "no-store" });
      S.ready = await res.json();
    } catch { S.ready = { status: "unavailable", reasons: [L("API'ye ulaşılamıyor", "Cannot reach the API")], cameras: [], pending_outbox: 0 }; }
  }
  function parseProm(text) {
    const out = [];
    for (const line of text.split("\n")) {
      if (!line || line.startsWith("#")) continue;
      const m = line.match(/^([a-zA-Z_:][\w:]*)(\{([^}]*)\})?\s+(\S+)/);
      if (!m) continue;
      const labels = {};
      if (m[3]) for (const p of m[3].matchAll(/(\w+)="((?:[^"\\]|\\.)*)"/g)) labels[p[1]] = p[2];
      out.push({ name: m[1], labels, value: Number(m[4]) });
    }
    return out;
  }
  const metric = (name, labels = {}) => {
    const hit = (S.metrics || []).find((m) => m.name === name
      && Object.entries(labels).every(([k, v]) => m.labels[k] === v));
    return hit ? hit.value : null;
  };
  async function loadMetrics() {
    try { S.metrics = parseProm(await (await api("/metrics")).text()); } catch { S.metrics = null; }
  }
  async function safe(fn) { try { await fn(); } catch (e) { if (e.status === 401) throw e; } }
  function startPolling() {
    const every = (fn, ms) => S.timers.push(setInterval(() => safe(fn).then(refresh), ms));
    every(loadRuntime, 3000);
    every(loadReady, 5000);
    every(loadMetrics, 10000);
    every(loadEvents, 30000);
    S.timers.push(setInterval(() => { const c = $("#clock"); if (c) c.textContent = clockText(); }, 1000));
    S.timers.push(setInterval(refresh, 5000));
  }
  const clockText = () => new Date().toLocaleString(LOC, { weekday: "short", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit" });

  // ------------------------------------------------------------------ giriş / çıkış
  function renderLogin(message = "") {
    stopAll();
    $("#app").innerHTML = `
      <div class="login"><form class="box" id="login-form" autocomplete="off">
        <div class="brand"><img src="icon.svg" alt=""><div><h1>SafeSchool AI</h1><p>${L("Operatör konsolu", "Operator console")}</p></div></div>
        <label for="key">${L("API anahtarı", "API key")}</label>
        <input id="key" type="password" placeholder="${L("Anahtarınızı girin", "Enter your key")}" autofocus required>
        <div class="err" id="err">${esc(message)}</div>
        <button class="btn primary lg" type="submit">${L("Giriş yap", "Sign in")}</button>
        <div class="fine">${L("Anahtar yalnızca bu tarayıcı sekmesinde tutulur, sekme kapanınca silinir. Bu konsoldaki her uyarı bir <b>olası olay</b> bildirimidir; karar her zaman operatöre aittir.",
          "The key is kept only in this browser tab and is deleted when the tab closes. Every alert in this console is a <b>possible event</b>; the decision always belongs to the operator.")}</div>
        <div class="fine" style="margin-top:10px"><a href="#" id="lang-switch">${L("English", "Türkçe")}</a></div>
      </form></div>`;
    $("#lang-switch").onclick = (e) => { e.preventDefault(); setLang(L("en", "tr")); };
    $("#login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      ensureAudio();
      const key = $("#key").value.trim();
      if (!key) return;
      S.key = key;
      try {
        S.me = await getJson("/users/me");
        sessionStorage.setItem("ss.key", key);
        await boot();
      } catch (err) {
        S.key = "";
        $("#err").textContent = err.status === 401 ? L("Anahtar geçersiz.", "Invalid key.") : L("API'ye ulaşılamıyor.", "Cannot reach the API.");
      }
    });
  }
  function setLang(lang) { localStorage.setItem("ss.lang", lang); location.reload(); }
  function stopAll() {
    for (const t of S.timers) { clearInterval(t); clearTimeout(t); }
    S.timers = [];
    if (S.ws) { const ws = S.ws; S.ws = null; ws.close(); }
    S.tiles.clear();
  }
  function logout(message = "") {
    stopAll();
    sessionStorage.removeItem("ss.key");
    S.key = ""; S.me = null; S.events.clear(); S.audit.clear();
    for (const url of S.snaps.values()) if (url) URL.revokeObjectURL(url);
    S.snaps.clear(); S.viewed.clear();
    renderLogin(message);
  }

  async function boot() {
    renderShell();
    $("#main").innerHTML = `<div class="empty"><b>${L("Yükleniyor…", "Loading…")}</b></div>`;
    await Promise.all([
      safe(async () => { S.system = await getJson(`/system?lang=${LANG}`); }),
      safe(loadEvents), safe(loadRuntime), safe(loadReady), safe(loadMetrics),
    ]);
    S.startedAt = now();
    connectWs();
    startPolling();
    route();
  }

  // ------------------------------------------------------------------ çerçeve
  const PAGES = {
    canli: { t: L("Canlı izleme", "Live view"), s: L("Kameralar ve bekleyen uyarılar", "Cameras and pending alerts"), icon: "live", nav: L("Canlı", "Live") },
    olaylar: { t: L("Olay inceleme", "Event review"), s: L("Her uyarı bir olası olaydır; karar operatörün", "Every alert is a possible event; the operator decides"), icon: "list", nav: L("Olaylar", "Events") },
    raporlar: { t: L("Raporlar", "Reports"), s: L("Olay dağılımı ve inceleme sonuçları", "Event breakdown and review outcomes"), icon: "chart", nav: L("Raporlar", "Reports") },
    sistem: { t: L("Sistem", "System"), s: L("Kameralar, modüller ve uyarı iletimi", "Cameras, modules and alert delivery"), icon: "server", nav: L("Sistem", "System") },
    ayarlar: { t: L("Ayarlar", "Settings"), s: L("Konsol, hesap ve gelişmiş ayarlar", "Console, account and advanced settings"), icon: "gear", nav: L("Ayarlar", "Settings") },
  };
  function renderShell() {
    const nav = (k) => `<a class="nav" href="#/${k}" data-nav="${k}">${ICON[PAGES[k].icon]}<span>${PAGES[k].nav}</span>${k === "olaylar" ? '<span class="badge hidden" id="nav-badge"></span>' : ""}</a>`;
    const initials = (S.me?.username || "?").slice(0, 2).toUpperCase();
    $("#app").innerHTML = `
      <div class="shell">
        <nav class="rail" aria-label="${L("Sayfalar", "Pages")}"><img class="logo" src="icon.svg" alt="SafeSchool AI">
          ${nav("canli")}${nav("olaylar")}${nav("raporlar")}${nav("sistem")}<div class="spacer"></div>${nav("ayarlar")}</nav>
        <header class="topbar">
          <div><div class="title" id="ptitle"></div><div class="sub" id="psub"></div></div>
          <div class="grow"></div>
          <span class="conn" id="conn"></span>
          <span class="clock" id="clock">${esc(clockText())}</span>
          <span class="user"><span class="avatar">${esc(initials)}</span><span>${esc(S.me?.username || "")}<br><span class="dim">${S.me?.role === "admin" ? L("Yönetici", "Admin") : L("Operatör", "Operator")}</span></span></span>
          <button class="btn ghost" id="logout" title="${L("Çıkış yap", "Sign out")}" style="width:36px;padding:0">${ICON.logout}</button>
        </header>
        <main id="main"></main>
      </div>`;
    $("#logout").onclick = () => logout();
    renderConn();
  }
  function renderConn() {
    const el = $("#conn");
    if (!el) return;
    const map = { on: ["on", L("Canlı bağlantı", "Live connection")], part: ["part", L("Yeniden bağlanıyor…", "Reconnecting…")], off: ["off", L("Bağlantı yok", "Not connected")] };
    const [cls, label] = map[S.wsState] || map.off;
    el.innerHTML = `<span class="dot ${cls}"></span>${label}`;
  }

  // ------------------------------------------------------------------ yönlendirme
  function route() {
    if (!S.me) return;
    const parts = location.hash.replace(/^#\/?/, "").split("/");
    const page = PAGES[parts[0]] ? parts[0] : "canli";
    const id = parts[1] ? Number(parts[1]) : null;
    const changedPage = page !== S.page || !$("#main").dataset.page;
    S.page = page;
    if (page === "olaylar") S.selected = Number.isFinite(id) ? id : S.selected;
    document.querySelectorAll(".rail a.nav").forEach((a) => a.classList.toggle("active", a.dataset.nav === page));
    $("#ptitle").textContent = PAGES[page].t;
    $("#psub").textContent = PAGES[page].s;
    const main = $("#main");
    if (changedPage) {
      S.tiles.clear();
      main.dataset.page = page;
      main.className = page === "olaylar" ? "flush" : "";
      MOUNT[page]();
    }
    refresh();
  }
  function refresh() {
    if (!S.me || !$("#main")) return;
    updateTitle();
    const fn = UPDATE[S.page];
    if (fn) fn();
  }

  // ================================================================== CANLI
  function cameraIds() {
    const ids = new Set((S.system?.sources || []).map((s) => s.id));
    for (const r of S.runtime) ids.add(r.camera_id);
    return [...ids];
  }
  function camState(r) {
    if (!r) return ["off", L("Durum yok", "No status")];
    if (r.stale) return ["off", L("Güncel değil", "Not up to date")];
    if (r.event_write_failures) return ["off", L("Yazım hatası", "Write error")];
    if (r.load_shedding_active) return ["part", L("Yük altında", "Under load")];
    return ["on", L("Çalışıyor", "Running")];
  }
  function streamBase() {
    const saved = localStorage.getItem("ss.stream");
    if (saved !== null) return saved.replace(/\/+$/, "");
    if (S.system?.stream_url) {
      // "/stream" gibi yol: yayın aynı kaynaktan (Caddy) gelir.
      const u = S.system.stream_url.startsWith("/") ? location.origin + S.system.stream_url : S.system.stream_url;
      return u.replace(/\/stream\/?$/, "").replace(/\/+$/, "");
    }
    return `${location.protocol}//${location.hostname}:8090`;
  }
  function kpisHtml() {
    const open = openEvents();
    const crit = open.filter((e) => e.severity === "KRITIK").length;
    const day = allEvents().filter((e) => e.created_at >= now() - 86400).length;
    const ids = cameraIds();
    const working = ids.filter((id) => camState(S.runtime.find((r) => r.camera_id === id))[0] !== "off").length;
    const rs = S.ready?.status;
    const ready = rs === "ok" ? [L("Hazır", "Ready"), "var(--ok)"] : rs === "degraded" ? [L("Dikkat", "Attention"), "var(--warn)"] : [L("Erişilemiyor", "Unreachable"), "var(--crit)"];
    const k = (v, l, c, extra = "") => `<div class="kpi ${extra}"><span class="bar" style="--c:${c}"></span><div class="v">${v}</div><div class="l">${l}</div></div>`;
    return k(open.length, L("Bekleyen uyarı", "Pending alerts"), "var(--warn)")
      + k(crit, L("Kritik, açık", "Critical, open"), "var(--crit)", crit ? "alert" : "")
      + k(day, L("Son 24 saatte olay", "Events in last 24 h"), "var(--info)")
      + k(`${working}<span class="dim" style="font-size:18px">/${ids.length}</span>`, L("Çalışan kamera", "Cameras running"), "var(--ok)")
      + k(`<span style="color:${ready[1]}">${ready[0]}</span>`, L("Sistem durumu", "System status"), ready[1]);
  }
  function mountLive() {
    $("#main").innerHTML = `
      <div class="kpis" id="kpis"></div>
      <div class="live">
        <section>
          <div class="row mb"><span class="label">${L("Kameralar", "Cameras")}</span><span class="dim" id="camcount"></span>
            <span class="grow"></span><span class="muted" style="font-size:12.5px">${L("Görüntüde yalnızca iskelet ve olay işaretleri çizilir; kimlik tutulmaz.", "Only skeletons and event markers are drawn; no identities are kept.")}</span></div>
          <div class="cams" id="cams"></div>
        </section>
        <aside class="card queue">
          <div class="card-h"><h3>${L("Bekleyen uyarılar", "Pending alerts")}</h3><span class="muted" id="qcount"></span></div>
          <div class="list" id="queue"></div>
        </aside>
      </div>`;
    $("#queue").addEventListener("click", (e) => {
      const it = e.target.closest("[data-id]");
      if (it) location.hash = `#/olaylar/${it.dataset.id}`;
    });
  }
  function makeTile(id) {
    const el = document.createElement("div");
    el.className = "cam";
    el.innerHTML = `
      <div class="view">
        <div class="noimg"><div>${ICON.cam}<div class="msg">${L("Görüntü akışı bekleniyor", "Waiting for video stream")}</div></div></div>
        <img alt="${esc(id)} ${L("kamerası canlı görüntü", "camera live view")}">
        <div class="overlay"><span class="tag"><span class="dot"></span><span class="st"></span></span>
          <span class="tag"><b>${esc(id)}</b></span><span class="tag rec"><span class="dot off" style="background:var(--crit)"></span>${L("CANLI", "LIVE")}</span></div>
      </div>
      <div class="banner hidden"></div>
      <div class="foot"></div>`;
    const img = el.querySelector("img");
    const tile = { el, img, src: "", retry: null, failed: false };
    img.addEventListener("error", () => {
      tile.failed = true;
      img.classList.add("hidden");
      el.querySelector(".noimg .msg").innerHTML = L("Görüntü akışına ulaşılamıyor.<br><span class=\"dim\">Pipeline <span class=\"mono\">--stream-port</span> ile başlatılmalı.</span>",
        "Cannot reach the video stream.<br><span class=\"dim\">Start the pipeline with <span class=\"mono\">--stream-port</span>.</span>");
      clearTimeout(tile.retry);
      tile.retry = setTimeout(() => { tile.src = ""; updateLive(); }, 10000);
    });
    S.tiles.set(id, tile);
    return tile;
  }
  function updateLive() {
    const kp = $("#kpis");
    if (!kp) return;
    kp.innerHTML = kpisHtml();
    const ids = cameraIds();
    $("#camcount").textContent = ids.length ? `${ids.length} ${L("kaynak", ids.length === 1 ? "source" : "sources")}` : "";
    const cams = $("#cams");
    if (!ids.length) {
      cams.innerHTML = `<div class="card empty" style="grid-column:1/-1">${ICON.cam}<b>${L("Henüz kamera raporu yok", "No camera reports yet")}</b>${L("Pipeline çalıştığında kameralar burada görünür.", "Cameras appear here once the pipeline runs.")}</div>`;
      S.tiles.clear();
    } else {
      if (cams.querySelector(".empty")) cams.innerHTML = "";
      // Az kamerada karolar büyür (1 → tam genişlik, 2-4 → iki sütun).
      cams.dataset.n = String(Math.min(ids.length, 5));
      const base = streamBase();
      for (const id of ids) {
        const tile = S.tiles.get(id) || makeTile(id);
        if (!tile.el.isConnected) cams.appendChild(tile.el);
        const r = S.runtime.find((x) => x.camera_id === id);
        const [cls, label] = camState(r);
        tile.el.querySelector(".overlay .dot").className = `dot ${cls}`;
        tile.el.querySelector(".overlay .st").textContent = label;
        const want = base ? `${base}/stream/${encodeURIComponent(id)}` : "";
        if (want && tile.src !== want) {
          tile.src = want; tile.failed = false;
          tile.img.classList.remove("hidden");
          tile.img.src = want + (want.includes("?") ? "&" : "?") + "t=" + Date.now();
        } else if (!want) {
          tile.img.classList.add("hidden");
          tile.el.querySelector(".noimg .msg").textContent = L("Görüntü akışı adresi tanımlı değil (Ayarlar).", "No video stream address set (Settings).");
        }
        const recent = [...S.events.values()].filter((e) => e.camera_id === id && OPEN.has(e.status) && now() - e.created_at < 20)
          .sort((a, b) => b.created_at - a.created_at)[0];
        const banner = tile.el.querySelector(".banner");
        if (recent) {
          const sev = sevOf(recent.severity);
          tile.el.classList.add("alerting");
          tile.el.style.setProperty("--c", sev.c);
          banner.style.setProperty("--c", sev.c);
          banner.innerHTML = `${ICON.alert.replace("<svg", '<svg width="18" height="18" style="color:' + sev.c + '"')}<span>${esc(phrase(recent.event_type))}</span>${sevChip(recent.severity)}`;
          banner.classList.remove("hidden");
        } else {
          tile.el.classList.remove("alerting");
          banner.classList.add("hidden");
        }
        // Uyarı şeridi görüntünün üstüne değil alt bilgi satırının yerine gelir:
        // yere düşen kişi gibi uyarının konusu kapanmaz, karo boyu değişmez.
        tile.el.querySelector(".foot").classList.toggle("hidden", Boolean(recent));
        tile.el.querySelector(".foot").innerHTML = r
          ? `<span>${L("İşlem", "Processing")} <b>${ms(r.processing_ms ?? r.last_inference_ms)}</b></span><span>${L("Gecikme", "Latency")} <b>${ms(r.last_frame_latency_ms)}</b></span>
             <span>${L("Kare", "Frames")} <b>${num(r.frames_processed, 0)}</b></span>${r.dropped_frames ? `<span>${L("Atlanan", "Dropped")} <b>${num(r.dropped_frames, 0)}</b></span>` : ""}
             <span class="grow"></span><span>${L("Son rapor", "Last report")} <b>${ago(r.updated_at)}</b></span>`
          : `<span>${L("Bu kamera henüz durum raporlamadı.", "This camera has not reported yet.")}</span>`;
      }
      for (const [id, tile] of S.tiles) if (!ids.includes(id)) { tile.el.remove(); S.tiles.delete(id); }
    }
    const open = sortOpen(openEvents());
    $("#qcount").textContent = open.length ? `${open.length} ${L("olay", open.length === 1 ? "event" : "events")}` : "";
    $("#queue").innerHTML = open.length
      ? open.slice(0, 60).map((e) => {
        const sev = sevOf(e.severity);
        const fresh = now() - e.created_at < 8 && !S.animated.has(e.id) ? " fresh" : "";
        S.animated.add(e.id);
        return `<div class="qitem${fresh}" data-id="${e.id}" style="--c:${sev.c}" tabindex="0">
          <div class="bar"></div>
          <div><div class="t">${esc(PHRASE[e.event_type] || typeLabel(e.event_type))}</div>
            <div class="m">${esc(e.camera_id)}${e.zone_name ? " · " + esc(e.zone_name) : ""} · #${e.id}</div></div>
          <div class="r">${sevChip(e.severity)}<span>${e.status === "INCELENIYOR" ? L("İnceleniyor · ", "In review · ") : ""}${ago(e.created_at)}</span></div></div>`;
      }).join("")
      : `<div class="empty">${ICON.check.replace("<svg", '<svg style="color:var(--ok)"')}<b>${L("Bekleyen uyarı yok", "No pending alerts")}</b>${L("Yeni bir olası olay olduğunda burada ve sesli bildirimle görünür.", "A new possible event appears here, with a sound alert.")}</div>`;
  }

  // ================================================================== OLAYLAR
  const TABS = [
    ["bekleyen", L("Yeni", "New"), (e) => e.status === "YENI"],
    ["inceleniyor", L("İnceleniyor", "In review"), (e) => e.status === "INCELENIYOR"],
    ["kapanan", L("Kapanan", "Closed"), (e) => CLOSED.has(e.status)],
    ["tumu", L("Tümü", "All"), () => true],
  ];
  const RANGES = { "1h": 3600, today: null, "24h": 86400, "7d": 7 * 86400, all: Infinity };
  function inRange(e, range) {
    if (range === "all") return true;
    if (range === "today") { const d = new Date(); d.setHours(0, 0, 0, 0); return e.created_at >= d.getTime() / 1000; }
    return e.created_at >= now() - RANGES[range];
  }
  function baseFiltered() {
    const f = S.filters;
    const q = f.q.trim().toLowerCase().replace(/^#/, "");
    return allEvents().filter((e) => (!f.type || e.event_type === f.type) && (!f.sev || e.severity === f.sev)
      && (!f.cam || e.camera_id === f.cam) && inRange(e, f.range)
      && (!q || String(e.id) === q || (e.zone_name || "").toLowerCase().includes(q)
        || typeLabel(e.event_type).toLowerCase().includes(q) || e.camera_id.toLowerCase().includes(q)));
  }
  function visibleList() {
    const pred = TABS.find((t) => t[0] === S.filters.tab)[2];
    const list = baseFiltered().filter(pred);
    return S.filters.tab === "bekleyen" || S.filters.tab === "inceleniyor" ? sortOpen(list) : list.sort((a, b) => b.created_at - a.created_at);
  }
  function mountEvents() {
    const types = [...new Set(allEvents().map((e) => e.event_type))].sort();
    const cams = cameraIds();
    for (const e of allEvents()) if (!cams.includes(e.camera_id)) cams.push(e.camera_id);
    const opt = (v, l, cur) => `<option value="${esc(v)}"${v === cur ? " selected" : ""}>${esc(l)}</option>`;
    const f = S.filters;
    $("#main").innerHTML = `
      <div class="review">
        <section class="side">
          <div class="filters">
            <div class="seg" id="tabs" role="tablist"></div>
            <div class="row">
              <select id="f-type" aria-label="${L("Tür", "Type")}">${opt("", L("Tüm türler", "All types"), f.type)}${Object.keys(TYPE).filter((t) => types.includes(t)).map((t) => opt(t, TYPE[t], f.type)).join("")}</select>
              <select id="f-sev" aria-label="${L("Önem", "Severity")}">${opt("", L("Tüm önemler", "All severities"), f.sev)}${Object.keys(SEV).map((s) => opt(s, SEV[s].l, f.sev)).join("")}</select>
            </div>
            <div class="row">
              <select id="f-cam" aria-label="${L("Kamera", "Camera")}">${opt("", L("Tüm kameralar", "All cameras"), f.cam)}${cams.map((c) => opt(c, c, f.cam)).join("")}</select>
              <select id="f-range" aria-label="${L("Zaman", "Time")}">${opt("1h", L("Son 1 saat", "Last hour"), f.range)}${opt("today", L("Bugün", "Today"), f.range)}${opt("24h", L("Son 24 saat", "Last 24 hours"), f.range)}${opt("7d", L("Son 7 gün", "Last 7 days"), f.range)}${opt("all", L("Tüm zamanlar", "All time"), f.range)}</select>
            </div>
            <input type="search" id="f-q" placeholder="${L("Ara: #numara, tür, kamera, bölge", "Search: #number, type, camera, zone")}" value="${esc(f.q)}">
          </div>
          <div class="elist" id="elist" role="listbox" aria-label="${L("Olaylar", "Events")}"></div>
          <div class="foot">${L('<span><kbd>↑</kbd><kbd>↓</kbd> gezin</span><span><kbd>İ</kbd> incele</span><span><kbd>D</kbd> doğrula</span><span><kbd>Y</kbd> yanlış alarm</span>',
              '<span><kbd>↑</kbd><kbd>↓</kbd> move</span><span><kbd>R</kbd> review</span><span><kbd>C</kbd> confirm</span><span><kbd>F</kbd> false alarm</span>')}</div>
        </section>
        <section class="detail" id="detail"></section>
      </div>`;
    const bind = (id, key) => $(id).addEventListener("input", (e) => { S.filters[key] = e.target.value; updateEvents(); });
    bind("#f-type", "type"); bind("#f-sev", "sev"); bind("#f-cam", "cam"); bind("#f-range", "range"); bind("#f-q", "q");
    $("#tabs").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tab]");
      if (b) { S.filters.tab = b.dataset.tab; updateEvents(); }
    });
    $("#elist").addEventListener("click", (e) => {
      const it = e.target.closest("[data-id]");
      if (it) location.hash = `#/olaylar/${it.dataset.id}`;
    });
    $("#detail").addEventListener("click", onDetailClick);
    $("#detail").addEventListener("change", onDetailChange);
  }
  function updateEvents() {
    const tabs = $("#tabs");
    if (!tabs) return;
    const base = baseFiltered();
    tabs.innerHTML = TABS.map(([k, l, p]) => `<button data-tab="${k}" class="${S.filters.tab === k ? "on" : ""}" role="tab">${l}<span class="n">${base.filter(p).length}</span></button>`).join("");
    const list = visibleList();
    const el = $("#elist");
    const scroll = el.scrollTop;
    el.innerHTML = list.length ? list.map((e) => {
      const sev = sevOf(e.severity);
      return `<div class="eitem${S.selected === e.id ? " sel" : ""}" data-id="${e.id}" style="--c:${sev.c}" role="option" aria-selected="${S.selected === e.id}">
        <div class="bar"></div>
        <div><div class="t"><span class="id">#${e.id}</span>${esc(typeLabel(e.event_type))}</div>
          <div class="m">${esc(e.camera_id)}${e.zone_name ? " · " + esc(e.zone_name) : ""} · ${fmtDate(e.created_at)}</div></div>
        <div class="r">${sevChip(e.severity)}${stChip(e.status)}</div></div>`;
    }).join("") : `<div class="empty">${ICON.inbox}<b>${L("Bu filtrede olay yok", "No events for this filter")}</b>${L("Filtreleri değiştirin.", "Change the filters.")}</div>`;
    el.scrollTop = scroll;
    renderDetail();
  }

  async function ensureDetail(id) {
    if (S.loading.has(id)) return;
    S.loading.add(id);
    try { await loadDetailParts(id); } finally { S.loading.delete(id); }
    if (S.selected === id && S.page === "olaylar") renderDetail();
  }
  async function loadDetailParts(id) {
    if (!S.viewed.has(id)) {
      S.viewed.add(id);
      try { upsertEvent(await getJson(`/events/${id}`)); } catch (e) { if (e.status === 404) { S.events.delete(id); } }
    }
    if (!S.snaps.has(id)) {
      S.snaps.set(id, null);
      const ev = S.events.get(id);
      if (ev && ev.snapshot_path) {
        try {
          const blob = await (await api(`/events/${id}/snapshot`)).blob();
          S.snaps.set(id, URL.createObjectURL(blob));
        } catch { S.snaps.set(id, ""); }
      } else S.snaps.set(id, "");
    }
    if (!S.audit.has(id)) {
      try { S.audit.set(id, await getJson(`/events/${id}/audit`)); } catch { S.audit.set(id, []); }
    }
  }

  function whyRows(e) {
    const rows = [];
    rows.push(`<div class="w"><span class="n">${L("Model skoru", "Model score")}</span><span class="v">${pct(e.score, 0)}</span><div class="meter"><i style="width:${Math.max(2, Math.min(100, e.score * 100))}%"></i></div></div>`);
    for (const [k, v] of Object.entries(e.details || {})) {
      if (HIDDEN_DETAIL.has(k) || v == null || typeof v === "object") continue;
      const [label, kind] = DETAIL[k] || [k.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase()), typeof v === "number" ? "num" : "t"];
      let val;
      if (kind === "s") val = secs(v);
      else if (kind === "p") val = pct(v, 1);
      else if (kind === "n") val = num(v, 0);
      else if (kind === "deg") val = num(v, 0) + "°";
      else if (kind === "x") val = num(v, 1) + "×";
      else if (typeof v === "number") val = num(v, 2);
      else val = esc(v);
      const meter = kind === "p" ? `<div class="meter"><i style="width:${Math.max(2, Math.min(100, v * 100))}%"></i></div>` : "";
      rows.push(`<div class="w"><span class="n">${esc(label)}</span><span class="v">${val}</span>${meter}</div>`);
    }
    return rows.join("");
  }
  function timelineHtml(e) {
    const items = [
      { t: e.started_at, a: L("Durum ilk görüldü", "Situation first seen"), b: L("Sistem · kamera analizi", "System · camera analysis"), c: "var(--dim)" },
      { t: Math.max(e.created_at, e.started_at), a: L("Uyarı oluşturuldu", "Alert raised"), b: L("Sistem · olası olay olarak", "System · as a possible event"), c: sevOf(e.severity).c },
    ];
    if (e.ended_at) items.push({ t: Math.max(e.ended_at, e.started_at), a: L("Durum sona erdi", "Situation ended"), b: L("Sistem", "System"), c: "var(--dim)" });
    for (const a of S.audit.get(e.id) || []) {
      let label = AUDIT[a.action];
      let color = "var(--dim)";
      if (!label && a.action.startsWith("durum_degisti:")) {
        const st = a.action.split(":")[1];
        label = L("Durum: ", "Status: ") + (STATUS[st] || st);
        color = STATUS_COLOR[st] || color;
      }
      items.push({ t: a.timestamp, a: label || a.action, b: a.user === "sistem" ? L("Sistem", "System") : a.user, c: color });
    }
    items.sort((x, y) => x.t - y.t);
    return `<ul class="timeline">${items.map((i) => `<li style="--c:${i.c}"><div class="a">${esc(i.a)}</div><div class="b">${esc(i.b)} · ${fmtDate(i.t)}</div></li>`).join("")}</ul>`;
  }
  function checklistHtml(e) {
    const kind = e.severity === "KRITIK" ? "full" : (e.severity === "BILGI" ? "info" : (["FALL", "IMMOBILE"].includes(e.event_type) ? "care" : "full"));
    const items = CHECKLIST[kind];
    const done = JSON.parse(localStorage.getItem(`ss.chk.${e.id}`) || "[]");
    return `<div class="checklist">
      <h3>${ICON.alert}${kind === "info" ? L("Müdahale kontrol listesi", "Response checklist") : L("Acil durum kontrol listesi", "Emergency checklist")}</h3>
      <p>${L("Olay operatör tarafından doğrulandı. Bu liste yalnızca hatırlatmadır; sistem kimseyi otomatik aramaz.", "The operator confirmed this event. This list is only a reminder; the system never calls anyone automatically.")}</p>
      ${items.map((it, i) => `<label class="${done.includes(i) ? "done" : ""}"><input type="checkbox" data-chk="${i}" ${done.includes(i) ? "checked" : ""}><span>${esc(it)}</span></label>`).join("")}
    </div>`;
  }
  function renderDetail() {
    const box = $("#detail");
    if (!box) return;
    const id = S.selected;
    const e = id != null ? S.events.get(id) : null;
    if (!e) {
      S.detailSig = "";
      box.dataset.id = "";
      box.innerHTML = `<div class="empty" style="height:100%">${ICON.list}<b>${id != null ? L("Olay bulunamadı", "Event not found") : L("Bir olay seçin", "Select an event")}</b>${L("Soldaki listeden bir olay seçerek görüntüsünü, nedenini ve geçmişini inceleyin.", "Pick an event on the left to see its image, the reason for the alert and its history.")}</div>`;
      return;
    }
    if (!S.viewed.has(id) || !S.snaps.has(id) || !S.audit.has(id)) ensureDetail(id);
    // Aynı içerik tekrar çizilmez: kaydırma konumu ve görüntü korunur.
    const sig = JSON.stringify([e, S.snaps.get(id), (S.audit.get(id) || []).length, Math.floor(now() / 30)]);
    if (sig === S.detailSig && box.dataset.id === String(id)) return;
    S.detailSig = sig;
    box.dataset.id = String(id);
    const sev = sevOf(e.severity);
    const snap = S.snaps.get(id);
    const people = (e.track_ids || []).length;
    const dur = (e.ended_at || e.last_seen_at || e.started_at) - e.started_at;
    let actions;
    if (e.status === "YENI") actions = `<button class="btn primary lg" data-do="INCELENIYOR">${ICON.eye}${L("İncelemeye al <kbd>İ</kbd>", "Start review <kbd>R</kbd>")}</button><span class="note">${L("İncelemeye aldığınızda diğer operatörler olayın sizde olduğunu görür.", "Other operators will see that you are handling this event.")}</span>`;
    else if (e.status === "INCELENIYOR") actions = `<button class="btn danger lg" data-do="DOGRULANDI">${ICON.check}${L("Doğrula <kbd>D</kbd>", "Confirm <kbd>C</kbd>")}</button><button class="btn lg" data-do="YANLIS_ALARM">${ICON.x}${L("Yanlış alarm <kbd>Y</kbd>", "False alarm <kbd>F</kbd>")}</button><span class="note">${L("Sistem olayı kendi başına doğrulamaz; karar sizindir.", "The system never confirms an event by itself; the decision is yours.")}</span>`;
    else actions = `<span class="note">${L("Durum kesinleşti:", "Final status:")} <b>${esc(STATUS[e.status])}</b>. ${L("Başka işlem yapılamaz.", "No further action possible.")}</span>`;
    box.innerHTML = `
      <div class="dhead">
        <div class="grow"><h2>${esc(phrase(e.event_type))}</h2>
          <div class="chips">${sevChip(e.severity)}${stChip(e.status)}<span class="muted">#${e.id} · ${esc(e.camera_id)}${e.zone_name ? " · " + esc(e.zone_name) : ""} · ${ago(e.created_at)}</span></div></div>
      </div>
      <div class="actions">${actions}</div>
      ${e.status === "DOGRULANDI" ? checklistHtml(e) : ""}
      <div class="dgrid" style="margin-top:16px">
        <div class="stack">
          <div class="snap" data-zoom="${snap ? "1" : ""}">${snap ? `<img src="${snap}" alt="${L("Olay anı görüntüsü", "Image from the event")}"><span class="tag hint chip" style="color:var(--text);background:rgba(5,8,13,.75)">${ICON.zoom.replace("<svg", '<svg width="14" height="14"')} ${L("Büyüt", "Enlarge")}</span>`
            : `<div class="empty">${ICON.cam}<b>${snap === null ? L("Görüntü yükleniyor…", "Loading image…") : L("Görüntü yok", "No image")}</b>${snap === "" ? L("Saklama süresi dolmuş ya da kaydedilememiş olabilir.", "The retention period may have passed or it could not be saved.") : ""}</div>`}</div>
          <div class="card"><div class="card-h"><h3>${L("Neden uyarı verildi?", "Why was this alert raised?")}</h3><span class="muted">${L("Sistemin ölçtüğü değerler", "Values the system measured")}</span></div><div class="card-b why">${whyRows(e)}</div></div>
        </div>
        <div class="stack">
          <div class="card"><div class="card-h"><h3>${L("Olay bilgisi", "Event details")}</h3></div><div class="card-b"><dl class="kv">
            <dt>${L("Tür", "Type")}</dt><dd>${esc(typeLabel(e.event_type))}</dd>
            <dt>${L("Önem", "Severity")}</dt><dd style="color:${sev.c}">${esc(sev.l)}</dd>
            <dt>${L("Kamera", "Camera")}</dt><dd>${esc(e.camera_id)}</dd>
            <dt>${L("Bölge", "Zone")}</dt><dd>${esc(e.zone_name || "—")}</dd>
            <dt>${L("Başlangıç", "Started")}</dt><dd>${fmtDate(e.started_at)}</dd>
            <dt>${L("Süre", "Duration")}</dt><dd>${secs(Math.max(0, dur))}${e.ended_at ? "" : L(" · sürüyor olabilir", " · may be ongoing")}</dd>
            <dt>${L("İlgili kişi", "People involved")}</dt><dd>${people ? people + L(" kişi", people === 1 ? " person" : " people") : "—"} <span class="dim">${L("(kimliksiz)", "(no identity)")}</span></dd>
          </dl></div></div>
          <div class="card"><div class="card-h"><h3>${L("İşlem geçmişi", "Audit trail")}</h3><span class="muted">${L("Her işlem kaydedilir", "Every action is logged")}</span></div><div class="card-b">${timelineHtml(e)}</div></div>
          <details class="card"><summary class="card-h" style="cursor:pointer;list-style:none"><h3>${L("Kaynak bilgisi", "Provenance")}</h3><span class="muted">${L("Hangi model ve ayarlar", "Which model and settings")}</span></summary><div class="card-b"><dl class="kv">
            <dt>Model</dt><dd class="mono">${esc(e.model_version || "—")}</dd>
            <dt>${L("Ayar özeti", "Config hash")}</dt><dd class="mono">${esc((e.config_hash || "—").slice(0, 12))}</dd>
            <dt>${L("Bölge sürümü", "Zone version")}</dt><dd class="mono">${esc((e.zone_version || "—").slice(0, 12))}</dd>
            <dt>${L("Oturum", "Run")}</dt><dd class="mono">${esc((e.pipeline_run_id || "—").slice(0, 12))}</dd>
          </dl></div></details>
        </div>
      </div>`;
  }
  function onDetailClick(ev) {
    const doBtn = ev.target.closest("[data-do]");
    if (doBtn) { askStatus(doBtn.dataset.do); return; }
    const zoom = ev.target.closest("[data-zoom='1']");
    if (zoom) openLightbox(zoom.querySelector("img").src);
  }
  function onDetailChange(ev) {
    const cb = ev.target.closest("[data-chk]");
    if (!cb || S.selected == null) return;
    const key = `ss.chk.${S.selected}`;
    const done = new Set(JSON.parse(localStorage.getItem(key) || "[]"));
    const i = Number(cb.dataset.chk);
    if (cb.checked) done.add(i); else done.delete(i);
    localStorage.setItem(key, JSON.stringify([...done]));
    cb.closest("label").classList.toggle("done", cb.checked);
  }
  function askStatus(target) {
    const e = S.events.get(S.selected);
    if (!e) return;
    const allowed = { YENI: ["INCELENIYOR"], INCELENIYOR: ["DOGRULANDI", "YANLIS_ALARM"] }[e.status] || [];
    if (!allowed.includes(target)) return;
    if (target === "INCELENIYOR") { setStatus(e, target); return; }
    const confirmText = target === "DOGRULANDI"
      ? [L("Olayı doğrula", "Confirm event"), `#${e.id} — ${phrase(e.event_type)}. ${L("Olayın gerçek olduğunu onaylıyorsunuz. Acil durum kontrol listesi açılacak; sistem kimseyi otomatik aramaz.", "You are confirming that this event is real. The emergency checklist will open; the system never calls anyone automatically.")}`, L("Doğrula", "Confirm"), "danger"]
      : [L("Yanlış alarm olarak kapat", "Close as false alarm"), `#${e.id} — ${typeLabel(e.event_type)}. ${L("Bu uyarıyı yanlış alarm olarak kapatıyorsunuz. İşlem geri alınamaz ve kaydedilir.", "You are closing this alert as a false alarm. This cannot be undone and is logged.")}`, L("Yanlış alarm", "False alarm"), ""];
    modal(confirmText[0], confirmText[1], confirmText[2], confirmText[3], () => setStatus(e, target));
  }
  async function setStatus(e, target) {
    try {
      const updated = await (await api(`/events/${e.id}/status`, { method: "PATCH", json: { status: target } })).json();
      upsertEvent(updated);
      S.audit.delete(e.id);
      toast({ title: `#${e.id} → ${STATUS[target]}`, body: typeLabel(e.event_type), color: STATUS_COLOR[target], timeout: 3500 });
      refresh();
    } catch (err) {
      toast({ title: L("Durum değiştirilemedi", "Status could not be changed"), body: err.status === 409 ? L("Olayın durumu başka bir operatör tarafından değiştirilmiş olabilir.", "Another operator may have changed this event.") : String(err.message || err), color: "var(--crit)" });
      safe(loadEvents).then(refresh);
    }
  }

  // ------------------------------------------------------------------ modal / büyütme
  function modal(title, text, okLabel, okClass, onOk) {
    const root = $("#modal-root");
    root.innerHTML = `<div class="modal-bg"><div class="modal" role="dialog" aria-modal="true" aria-labelledby="m-t">
      <h3 id="m-t">${esc(title)}</h3><p>${esc(text)}</p>
      <div class="row"><button class="btn" data-m="no">${L("Vazgeç", "Cancel")}</button><button class="btn ${okClass || "primary"}" data-m="ok">${esc(okLabel)}</button></div></div></div>`;
    const close = () => { root.innerHTML = ""; };
    root.querySelector("[data-m=no]").onclick = close;
    root.querySelector("[data-m=ok]").onclick = () => { close(); onOk(); };
    root.querySelector(".modal-bg").onclick = (e) => { if (e.target.classList.contains("modal-bg")) close(); };
    root.querySelector("[data-m=ok]").focus();
  }
  function openLightbox(src) {
    const root = $("#modal-root");
    root.innerHTML = `<div class="lightbox" title="${L("Kapatmak için tıklayın", "Click to close")}"><img src="${src}" alt="${L("Olay anı görüntüsü (büyük)", "Image from the event (large)")}"></div>`;
    root.firstElementChild.onclick = () => { root.innerHTML = ""; };
  }
  document.addEventListener("keydown", (e) => {
    const root = $("#modal-root");
    if (e.key === "Escape" && root && root.innerHTML) { root.innerHTML = ""; return; }
    if (!S.me || S.page !== "olaylar" || (root && root.innerHTML)) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    const list = visibleList();
    const idx = list.findIndex((x) => x.id === S.selected);
    const k = e.key.toLocaleLowerCase("tr-TR");
    if (k === "arrowdown" || k === "j") { e.preventDefault(); const n = list[Math.min(list.length - 1, idx + 1)]; if (n) location.hash = `#/olaylar/${n.id}`; }
    else if (k === "arrowup" || k === "k") { e.preventDefault(); const n = list[Math.max(0, idx - 1)]; if (n) location.hash = `#/olaylar/${n.id}`; }
    else if (k === L("i", "r") || (LANG === "tr" && k === "ı")) askStatus("INCELENIYOR");
    else if (k === L("d", "c")) askStatus("DOGRULANDI");
    else if (k === L("y", "f")) askStatus("YANLIS_ALARM");
  });

  // ================================================================== RAPORLAR
  function mountReports() {
    $("#main").innerHTML = `<div class="row mb"><div class="seg" id="rrange"></div><span class="grow"></span><span class="muted" id="rnote"></span></div><div id="rbody"></div>`;
    $("#rrange").addEventListener("click", (e) => {
      const b = e.target.closest("[data-r]");
      if (b) { S.reportRange = b.dataset.r; updateReports(); }
    });
  }
  function updateReports() {
    const seg = $("#rrange");
    if (!seg) return;
    const ranges = [["24h", L("Son 24 saat", "Last 24 hours")], ["7d", L("Son 7 gün", "Last 7 days")], ["30d", L("Son 30 gün", "Last 30 days")], ["all", L("Tümü", "All")]];
    seg.innerHTML = ranges.map(([k, l]) => `<button data-r="${k}" class="${S.reportRange === k ? "on" : ""}">${l}</button>`).join("");
    const span = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400, all: Infinity }[S.reportRange];
    const evs = allEvents().filter((e) => e.created_at >= now() - span);
    const reviewed = evs.filter((e) => e.status === "DOGRULANDI" || e.status === "YANLIS_ALARM");
    const fa = evs.filter((e) => e.status === "YANLIS_ALARM").length;
    const conf = evs.filter((e) => e.status === "DOGRULANDI").length;
    const k = (v, l, c) => `<div class="kpi"><span class="bar" style="--c:${c}"></span><div class="v">${v}</div><div class="l">${l}</div></div>`;
    const byType = {};
    for (const e of evs) {
      const t = (byType[e.event_type] ||= { total: 0, YENI: 0, INCELENIYOR: 0, DOGRULANDI: 0, YANLIS_ALARM: 0, ZAMAN_ASIMI: 0 });
      t.total++; t[e.status] = (t[e.status] || 0) + 1;
    }
    const types = Object.keys(byType).sort((a, b) => byType[b].total - byType[a].total);
    const max = Math.max(1, ...types.map((t) => byType[t].total));
    const order = ["DOGRULANDI", "YANLIS_ALARM", "INCELENIYOR", "YENI", "ZAMAN_ASIMI"];
    const bars = types.map((t) => {
      const v = byType[t];
      const segs = order.map((s) => v[s] ? `<i style="width:${(v[s] / max) * 100}%;background:${STATUS_COLOR[s]}" title="${esc(STATUS[s])}: ${v[s]}"></i>` : "").join("");
      return `<div class="brow"><span class="n">${esc(typeLabel(t))}</span><div class="btrack">${segs}</div><span class="v">${v.total}</span></div>`;
    }).join("");
    const hours = new Array(24).fill(0);
    for (const e of evs) hours[new Date(e.created_at * 1000).getHours()]++;
    const hmax = Math.max(1, ...hours);
    const hist = hours.map((n, h) => `<div class="c" title="${String(h).padStart(2, "0")}:00 · ${n} ${L("olay", "events")}"><i style="height:${(n / hmax) * 100}%"></i><span>${h % 3 === 0 ? String(h).padStart(2, "0") : ""}</span></div>`).join("");
    const rows = types.map((t) => {
      const v = byType[t];
      const rev = v.DOGRULANDI + v.YANLIS_ALARM;
      return `<tr><td>${esc(typeLabel(t))}</td><td class="num">${v.total}</td><td class="num">${v.DOGRULANDI}</td><td class="num">${v.YANLIS_ALARM}</td><td class="num">${v.ZAMAN_ASIMI}</td><td class="num">${rev ? pct(v.YANLIS_ALARM / rev, 0) : "—"}</td></tr>`;
    }).join("");
    const measured = (S.system?.modules || []).filter((m) => m.measured);
    $("#rnote").textContent = `${evs.length} ${L("olay", evs.length === 1 ? "event" : "events")}`;
    $("#rbody").innerHTML = `
      <div class="kpis">${k(evs.length, L("Toplam olay", "Total events"), "var(--info)")}${k(reviewed.length, L("İncelenen", "Reviewed"), "var(--accent)")}${k(conf, L("Doğrulanan", "Confirmed"), "var(--crit)")}
        ${k(reviewed.length ? pct(fa / reviewed.length, 0) : "—", L("Yanlış alarm oranı (incelenenler)", "False alarm rate (reviewed)"), "var(--closed)")}${k(evs.filter((e) => OPEN.has(e.status)).length, L("Bekleyen", "Pending"), "var(--warn)")}</div>
      <div class="grid2 mb">
        <div class="card"><div class="card-h"><h3>${L("Türe göre olaylar", "Events by type")}</h3></div><div class="card-b">
          ${types.length ? `<div class="bars">${bars}</div><div class="legend" style="margin-top:16px">${order.map((s) => `<span><i style="background:${STATUS_COLOR[s]}"></i>${STATUS[s]}</span>`).join("")}</div>` : `<div class="empty"><b>${L("Bu aralıkta olay yok", "No events in this range")}</b></div>`}
        </div></div>
        <div class="card"><div class="card-h"><h3>${L("Saate göre dağılım", "By hour of day")}</h3><span class="muted">${L("Olayların oluştuğu saat", "Hour the events were raised")}</span></div><div class="card-b"><div class="hist">${hist}</div></div></div>
      </div>
      <div class="card mb"><div class="card-h"><h3>${L("İnceleme sonuçları", "Review outcomes")}</h3><span class="muted">${L("Yanlış alarm oranı yalnızca operatörün kapattığı olaylardan hesaplanır", "False alarm rate uses only events the operator closed")}</span></div>
        ${types.length ? `<table class="t"><thead><tr><th>${L("Tür", "Type")}</th><th class="num">${L("Toplam", "Total")}</th><th class="num">${L("Doğrulandı", "Confirmed")}</th><th class="num">${L("Yanlış alarm", "False alarm")}</th><th class="num">${L("Zaman aşımı", "Timed out")}</th><th class="num">${L("Yanlış alarm oranı", "False alarm rate")}</th></tr></thead><tbody>${rows}</tbody></table>` : `<div class="empty"><b>${L("Henüz veri yok", "No data yet")}</b></div>`}
      </div>
      <div class="card"><div class="card-h"><h3>${L("Çevrimdışı test sonuçları", "Offline test results")}</h3><span class="muted">${L("Açık veri setlerinde ölçüldü; canlı olaylardan hesaplanmaz", "Measured on public datasets, not computed from live events")}</span></div>
        <table class="t"><tbody>${measured.map((m) => `<tr><td style="width:240px"><b>${esc(m.name)}</b></td><td class="muted">${esc(m.measured)}</td><td class="num"><span class="st-${m.state}">${esc(m.state_label)}</span></td></tr>`).join("") || `<tr><td class="muted">${L("Yapılandırma okunamadı.", "Could not read the configuration.")}</td></tr>`}</tbody></table>
      </div>`;
  }

  // ================================================================== SİSTEM
  function mountSystem() { $("#main").innerHTML = `<div id="sbody"></div>`; }
  function updateSystem() {
    const body = $("#sbody");
    if (!body) return;
    const r = S.ready || { status: "unavailable", cameras: [], reasons: [], pending_outbox: 0 };
    const cams = S.runtime;
    const reasons = [];
    if (r.database === false || r.status === "unavailable") reasons.push(L("Veritabanına erişilemiyor.", "Cannot reach the database."));
    if (!cams.length) reasons.push(L("Hiçbir kamera durum raporlamadı; pipeline çalışmıyor olabilir.", "No camera has reported; the pipeline may not be running."));
    for (const c of cams) {
      if (c.stale) reasons.push(`${c.camera_id}: ${L("durum kaydı güncel değil.", "status report is out of date.")}`);
      if (c.event_write_failures) reasons.push(`${c.camera_id}: ${c.event_write_failures} ${L("olay yazım hatası.", "event write errors.")}`);
      if (c.load_shedding_active && !c.stale) reasons.push(`${c.camera_id}: ${L("yük altında; araç, sahipsiz nesne ve kalabalık modülleri seyrekleştirildi.", "under load; vehicle, unattended object and crowd modules run less often.")}`);
    }
    const st = r.status === "ok" ? [L("Sistem hazır", "System ready"), "var(--ok)", L("Tüm kameralar güncel, bildirimler iletiliyor.", "All cameras up to date, alerts are being delivered.")]
      : r.status === "degraded" ? [L("Dikkat gerekiyor", "Needs attention"), "var(--warn)", ""] : [L("Sisteme erişilemiyor", "System unreachable"), "var(--crit)", ""];
    const p50 = metric("safeschool_alert_delivery_seconds", { quantile: "0.5" });
    const p95 = metric("safeschool_alert_delivery_seconds", { quantile: "0.95" });
    const lat = (v) => (v == null || Number.isNaN(v) ? "—" : v < 1 ? num(v * 1000, 0) + " ms" : num(v, 1) + L(" sn", " s"));
    const k = (v, l, c) => `<div class="kpi"><span class="bar" style="--c:${c}"></span><div class="v">${v}</div><div class="l">${l}</div></div>`;
    const sys = S.system;
    const mods = (g) => (sys?.modules || []).filter((m) => m.group === g).map((m) => `<div class="mod"><span class="n">${esc(m.name)}</span><span class="st-${m.state}" style="font-weight:700">${esc(m.state_label)}</span><span class="h">${esc(m.how)}</span>${m.measured ? `<span class="r">${L("Ölçülen", "Measured")}: ${esc(m.measured)}</span>` : ""}</div>`).join("");
    const shedding = cams.some((c) => c.load_shedding_active);
    body.innerHTML = `
      <div class="banner-ready" style="--c:${st[1]}"><span class="dot ${r.status === "ok" ? "on" : r.status === "degraded" ? "part" : "off"}" style="width:12px;height:12px"></span>
        <div><div class="big">${st[0]}</div>${reasons.length ? `<ul>${reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : `<div class="muted">${st[2]}</div>`}</div></div>
      <div class="kpis">${k(cams.length, L("Raporlayan kamera", "Cameras reporting"), "var(--ok)")}${k(r.pending_outbox ?? "—", L("İletilmeyi bekleyen bildirim", "Alerts waiting for delivery"), "var(--warn)")}
        ${k(lat(p50), L("Olay → panel gecikmesi (ortanca)", "Event → console delay (median)"), "var(--accent)")}${k(lat(p95), L("Olay → panel gecikmesi (p95)", "Event → console delay (p95)"), "var(--accent)")}
        ${k(shedding ? `<span style="color:var(--warn)">${L("Devrede", "Active")}</span>` : L("Normal", "Normal"), L("Yük politikası", "Load policy"), shedding ? "var(--warn)" : "var(--ok)")}</div>
      <div class="card mb"><div class="card-h"><h3>${L("Kameralar", "Cameras")}</h3><span class="muted">${L("3 sn'de bir güncellenir", "Updated every 3 s")}</span></div>
        ${cams.length ? `<table class="t"><thead><tr><th>${L("Kamera", "Camera")}</th><th>${L("Durum", "Status")}</th><th class="num">${L("İşlenen kare", "Frames processed")}</th><th class="num">${L("Atlanan", "Dropped")}</th><th class="num">${L("Model süresi", "Model time")}</th><th class="num">${L("Kare işleme", "Frame processing")}</th><th class="num">${L("Gecikme", "Latency")}</th><th class="num">${L("Yazım kuyruğu", "Write queue")}</th><th class="num">${L("Yazım hatası", "Write errors")}</th><th>${L("Son rapor", "Last report")}</th></tr></thead><tbody>
          ${cams.map((c) => { const [cls, label] = camState(c); return `<tr><td><b>${esc(c.camera_id)}</b></td><td><span class="row" style="gap:8px"><span class="dot ${cls}"></span>${label}</span></td><td class="num">${num(c.frames_processed, 0)}</td><td class="num">${num(c.dropped_frames, 0)}</td><td class="num">${ms(c.last_inference_ms)}</td><td class="num">${ms(c.processing_ms)}</td><td class="num">${ms(c.last_frame_latency_ms)}</td><td class="num">${c.event_queue_depth}</td><td class="num">${c.event_write_failures}</td><td class="muted">${ago(c.updated_at)}</td></tr>`; }).join("")}
        </tbody></table>` : `<div class="empty">${ICON.server}<b>${L("Kamera raporu yok", "No camera reports")}</b>${L("Pipeline başlatıldığında kameralar burada görünür.", "Cameras appear here once the pipeline starts.")}</div>`}
      </div>
      <div class="grid2 mb">
        <div class="card"><div class="card-h"><h3>${L("Davranış modülleri", "Behaviour modules")}</h3><span class="muted">${L("İskelet tabanlı, piksel kullanmaz", "Skeleton based, no pixels")}</span></div><div class="card-b mods">${mods("davranis") || `<span class="muted">${L("Yapılandırma okunamadı.", "Could not read the configuration.")}</span>`}</div></div>
        <div class="card"><div class="card-h"><h3>${L("Nesne modülleri", "Object modules")}</h3><span class="muted">${L("Ayrı modeller", "Separate models")}</span></div><div class="card-b mods">${mods("nesne") || `<span class="muted">${L("Yapılandırma okunamadı.", "Could not read the configuration.")}</span>`}</div></div>
      </div>
      <div class="card"><div class="card-h"><h3>${L("Uyarı kuralları", "Alert rules")}</h3></div><div class="card-b"><dl class="kv" style="max-width:720px">
        <dt>${L("Zamansal doğrulama", "Temporal confirmation")}</dt><dd>${sys?.confirm_k != null ? L(`Son ${sys.confirm_n} pencerenin en az ${sys.confirm_k}'i (türe özel kurallar ayrıca uygulanır)`, `At least ${sys.confirm_k} of the last ${sys.confirm_n} windows (per-type rules also apply)`) : "—"}</dd>
        <dt>${L("Tekrar uyarı bekleme süresi", "Cooldown before a repeat alert")}</dt><dd>${sys?.cooldown_s != null ? secs(sys.cooldown_s) : "—"}</dd>
        <dt>${L("Tanımlı bölge", "Zones defined")}</dt><dd>${sys?.zone_count ?? "—"}</dd>
        <dt>${L("Yük politikası", "Load policy")}</dt><dd>${sys?.load_shedding_enabled ? L(`Açık · yük altında yalnızca ${sys.sheddable.map(typeLabel).join(", ")} seyrekleşir`, `On · under load only ${sys.sheddable.map(typeLabel).join(", ")} run less often`) : L("Kapalı", "Off")}</dd>
        <dt>${L("Her zaman korunan", "Always protected")}</dt><dd>${L("Düşme, hareketsiz kalma, kavga, silah, duman/alev", "Fall, lying still, fight, weapon, smoke/fire")}</dd>
      </dl></div></div>`;
  }

  // ================================================================== AYARLAR
  function mountSettings() {
    // Caddy arkasında (konsol /api/console/ altında) ayar paneli /panel/'dedir.
    const settingsUrl = localStorage.getItem("ss.settingsUrl") || (BASE ? `${location.origin}/panel/` : `${location.protocol}//${location.hostname}:8501`);
    $("#main").innerHTML = `
      <div class="stack" style="max-width:900px">
        <div class="card"><div class="card-h"><h3>${L("Konsol", "Console")}</h3><span class="muted">${L("Bu tarayıcıda saklanır", "Stored in this browser")}</span></div><div class="card-b form">
          <label for="s-lang">${L("Dil", "Language")}</label>
          <div class="row"><select id="s-lang" style="max-width:220px"><option value="tr"${LANG === "tr" ? " selected" : ""}>Türkçe</option><option value="en"${LANG === "en" ? " selected" : ""}>English</option></select></div>
          <label for="s-stream">${L("Görüntü akışı adresi", "Video stream address")}</label>
          <div class="row"><input id="s-stream" type="url" value="${esc(streamBase())}" placeholder="http://localhost:8090"><button class="btn" id="s-stream-save">${L("Kaydet", "Save")}</button></div>
          <span></span><span class="muted" style="font-size:12.5px">${L('Pipeline <span class="mono">--stream-port</span> ile çalıştığında kamera görüntüleri bu adresin <span class="mono">/stream/&lt;kamera&gt;</span> yolundan okunur.', 'When the pipeline runs with <span class="mono">--stream-port</span>, camera images are read from <span class="mono">/stream/&lt;camera&gt;</span> at this address.')}</span>
          <label for="s-sound">${L("Sesli bildirim", "Sound alerts")}</label>
          <div class="row"><label class="row" style="gap:8px;cursor:pointer"><input id="s-sound" type="checkbox" ${S.sound ? "checked" : ""} style="width:18px;height:18px">${L("Uyarı ve kritik olaylarda ses çal", "Play a sound for warning and critical events")}</label><button class="btn" id="s-test">${L("Sesi dene", "Test sound")}</button></div>
        </div></div>
        <div class="card"><div class="card-h"><h3>${L("Hesap", "Account")}</h3></div><div class="card-b form">
          <span class="muted">${L("Kullanıcı", "User")}</span><span><b>${esc(S.me?.username)}</b> · ${S.me?.role === "admin" ? L("Yönetici", "Admin") : L("Operatör", "Operator")}</span>
          <span class="muted">${L("API anahtarı", "API key")}</span><div class="row"><button class="btn" id="s-rotate">${L("Anahtarımı yenile", "Rotate my key")}</button><span class="muted" style="font-size:12.5px">${L("Eski anahtar hemen geçersiz olur; işlem kaydedilir.", "The old key stops working at once; the action is logged.")}</span></div>
        </div></div>
        <div class="card"><div class="card-h"><h3>${L("Bölge ve teneffüs ayarları", "Zones and break times")}</h3></div><div class="card-b">
          <p class="muted" style="margin-top:0">${L("Yasak bölge çizimi ve teneffüs/zil saatleri ayrı ayar panelinde düzenlenir; değişiklikleri çalışan sistem yeniden başlatmadan uygular.", "Restricted zones and break/bell times are edited in a separate settings panel; the running system applies changes without a restart.")}</p>
          <div class="row"><input id="s-settings" type="url" value="${esc(settingsUrl)}" style="max-width:360px"><a class="btn" id="s-open" href="${esc(settingsUrl)}" target="_blank" rel="noopener">${L("Ayar panelini aç", "Open settings panel")}</a></div>
        </div></div>
      </div>`;
    $("#s-lang").onchange = (e) => setLang(e.target.value);
    $("#s-stream-save").onclick = () => {
      localStorage.setItem("ss.stream", $("#s-stream").value.trim());
      S.tiles.clear();
      toast({ title: L("Görüntü akışı adresi kaydedildi", "Video stream address saved"), color: "var(--ok)", timeout: 3000 });
    };
    $("#s-sound").onchange = (e) => { S.sound = e.target.checked; localStorage.setItem("ss.sound", S.sound ? "1" : "0"); };
    $("#s-test").onclick = () => { const s = S.sound; S.sound = true; beep("UYARI"); S.sound = s; };
    $("#s-settings").oninput = (e) => { localStorage.setItem("ss.settingsUrl", e.target.value.trim()); $("#s-open").href = e.target.value.trim(); };
    $("#s-rotate").onclick = () => modal(L("API anahtarını yenile", "Rotate API key"), L("Yeni bir anahtar üretilecek ve eskisi hemen geçersiz olacak. Yeni anahtarı güvenli bir yere kaydedin.", "A new key will be created and the old one will stop working at once. Store the new key somewhere safe."), L("Yenile", "Rotate"), "", async () => {
      try {
        const out = await (await api("/users/me/rotate-key", { method: "POST" })).json();
        S.key = out.api_key;
        sessionStorage.setItem("ss.key", out.api_key);
        if (S.ws) { const ws = S.ws; S.ws = null; ws.close(); connectWs(); }
        $("#modal-root").innerHTML = `<div class="modal-bg"><div class="modal"><h3>${L("Yeni anahtarınız", "Your new key")}</h3><p>${L("Bu anahtar yalnızca şimdi gösterilir.", "This key is shown only now.")}</p><div class="keybox">${esc(out.api_key)}</div><div class="row" style="margin-top:16px"><button class="btn primary" id="k-ok">${L("Kaydettim", "I have saved it")}</button></div></div></div>`;
        $("#k-ok").onclick = () => { $("#modal-root").innerHTML = ""; };
      } catch (err) { toast({ title: L("Anahtar yenilenemedi", "Key could not be rotated"), body: String(err.message || err), color: "var(--crit)" }); }
    });
  }

  const MOUNT = { canli: mountLive, olaylar: mountEvents, raporlar: mountReports, sistem: mountSystem, ayarlar: mountSettings };
  const UPDATE = { canli: updateLive, olaylar: updateEvents, raporlar: updateReports, sistem: updateSystem, ayarlar: null };

  // ------------------------------------------------------------------ başlangıç
  window.addEventListener("hashchange", route);
  window.addEventListener("pointerdown", ensureAudio, { once: true });
  (async () => {
    if (!S.key) { renderLogin(); return; }
    try { S.me = await getJson("/users/me"); await boot(); } catch { logout(); }
  })();
})();
