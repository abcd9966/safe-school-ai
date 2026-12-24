/* SafeSchool AI · browser demo
 *
 * Runs the same pose model as the system (YOLO11n-pose, exported to ONNX at 320 px) with
 * ONNX Runtime Web (WebAssembly) and applies a JavaScript port of the system's FALL rule
 * (src/safeschool/analysis/detectors/fall.py) with the default thresholds from
 * configs/default.yaml. Nothing is uploaded: frames never leave the browser.
 *
 * Simplified on purpose: one person (the largest), no ByteTrack, no zones, no database.
 * The full system adds multi-person tracking, the alert manager and the operator console.
 */
"use strict";
(() => {
  // ---------------------------------------------------------------- language
  const LANG = new URLSearchParams(location.search).get("lang")
    || ((navigator.language || "").toLowerCase().startsWith("tr") ? "tr" : "en");
  const L = (en, tr) => (LANG === "tr" ? tr : en);
  document.documentElement.lang = LANG;
  for (const el of document.querySelectorAll("[data-en]")) el.innerHTML = L(el.dataset.en, el.dataset.tr);

  // ---------------------------------------------------------------- settings (configs/default.yaml)
  const SIZE = 320;
  const CONF = 0.4;                 // model.conf
  const KP_CONF = 0.3;              // model.keypoint_conf_threshold
  const FALL = { torsoAngleDeg: 60, aspectRatio: 1.0, hipDropSpeed: 1.2, windowS: 1.5, heightCollapseRatio: 0.5 };
  const CONFIRM_K = 3, CONFIRM_N = 5; // alerts.confirm_k / confirm_n
  const HISTORY_S = 4.0;
  const SKELETON = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6]];

  const $ = (s) => document.querySelector(s);
  const video = $("#video"), canvas = $("#overlay"), ctx = canvas.getContext("2d");
  const status = $("#status"), banner = $("#banner"), stage = $("#stage");
  const prep = document.createElement("canvas");
  prep.width = prep.height = SIZE;
  const pctx = prep.getContext("2d", { willReadFrequently: true });

  let session = null, running = false, mode = "", busy = false;
  let history = [], votes = [], alertUntil = 0, cooldownUntil = 0, fpsEma = 0, lastT = 0, lastVideoT = 0;

  // ---------------------------------------------------------------- model
  async function loadModel() {
    if (session) return session;
    status.textContent = L("Loading the pose model (about 12 MB, once)…", "Poz modeli yükleniyor (yaklaşık 12 MB, bir kez)…");
    ort.env.wasm.wasmPaths = new URL("./vendor/", location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    session = await ort.InferenceSession.create("./models/yolo11n-pose-320.onnx", {
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    return session;
  }

  // ---------------------------------------------------------------- inference
  function letterbox(src, w, h) {
    const scale = Math.min(SIZE / w, SIZE / h);
    const nw = Math.round(w * scale), nh = Math.round(h * scale);
    const px = Math.floor((SIZE - nw) / 2), py = Math.floor((SIZE - nh) / 2);
    pctx.fillStyle = "rgb(114,114,114)";
    pctx.fillRect(0, 0, SIZE, SIZE);
    pctx.drawImage(src, px, py, nw, nh);
    const rgba = pctx.getImageData(0, 0, SIZE, SIZE).data;
    const plane = SIZE * SIZE, chw = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      chw[i] = rgba[i * 4] / 255;
      chw[plane + i] = rgba[i * 4 + 1] / 255;
      chw[2 * plane + i] = rgba[i * 4 + 2] / 255;
    }
    return { tensor: new ort.Tensor("float32", chw, [1, 3, SIZE, SIZE]), scale, px, py };
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
    const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const inter = ix * iy, ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 0 ? inter / ua : 0;
  }

  function decode(out, lb) {
    const [, ch, n] = out.dims, d = out.data, people = [];
    for (let i = 0; i < n; i++) {
      const conf = d[4 * n + i];
      if (conf < CONF) continue;
      const cx = d[i], cy = d[n + i], w = d[2 * n + i], h = d[3 * n + i];
      const box = {
        x1: (cx - w / 2 - lb.px) / lb.scale, y1: (cy - h / 2 - lb.py) / lb.scale,
        x2: (cx + w / 2 - lb.px) / lb.scale, y2: (cy + h / 2 - lb.py) / lb.scale,
      };
      const kp = [];
      for (let k = 0; k < (ch - 5) / 3; k++) {
        kp.push([(d[(5 + k * 3) * n + i] - lb.px) / lb.scale, (d[(6 + k * 3) * n + i] - lb.py) / lb.scale, d[(7 + k * 3) * n + i]]);
      }
      people.push({ conf, box, kp });
    }
    people.sort((a, b) => b.conf - a.conf);
    const kept = [];
    for (const p of people) if (kept.every((q) => iou(p.box, q.box) < 0.5)) kept.push(p);
    return kept;
  }

  // ---------------------------------------------------------------- FALL rule (port of fall.py)
  const height = (b) => b.y2 - b.y1;
  function mid(p, a, b) {
    const A = p.kp[a], B = p.kp[b], okA = A[2] >= KP_CONF, okB = B[2] >= KP_CONF;
    if (okA && okB) return [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2];
    if (okA) return [A[0], A[1]];
    if (okB) return [B[0], B[1]];
    return null;
  }
  function torsoAngle(p) {
    const s = mid(p, 5, 6), h = mid(p, 11, 12);
    if (!s || !h) return null;
    return (Math.atan2(Math.abs(h[0] - s[0]), Math.abs(h[1] - s[1])) * 180) / Math.PI;
  }
  const aspect = (p) => (p.box.x2 - p.box.x1) / Math.max(1, height(p.box));
  const bodyY = (p) => { const h = mid(p, 11, 12); return h ? h[1] : (p.box.y1 + p.box.y2) / 2; };
  function collapsed(p, refH) {
    const a = torsoAngle(p);
    if (a == null) return false;
    if (a >= FALL.torsoAngleDeg && aspect(p) >= FALL.aspectRatio) return true;
    return refH > 0 && height(p.box) / refH <= FALL.heightCollapseRatio && a >= FALL.torsoAngleDeg * 0.5;
  }
  const dropSpeed = (y1, t1, y2, t2, ref) => (t2 - t1 > 0 ? ((y2 - y1) / ref) / (t2 - t1) : 0);
  function rapidDrop(win, refH) {
    if (win.length < 2 || refH <= 0) return 0;
    let best = 0, minObs = win[0], minY = bodyY(win[0]), prev = win[0], prevY = minY;
    for (const o of win.slice(1)) {
      const y = bodyY(o);
      const stepRef = Math.max(height(prev.box), height(o.box), 1);
      best = Math.max(best, dropSpeed(prevY, prev.t, y, o.t, stepRef), dropSpeed(minY, minObs.t, y, o.t, refH));
      if (y < minY) { minY = y; minObs = o; }
      prev = o; prevY = y;
    }
    return best;
  }
  /** Ilk anda hizli dusus + cokmus durus: fall.py `_find_fall_moment`. */
  function fallMoment(obs) {
    for (let i = 1; i < obs.length; i++) {
      const cur = obs[i];
      const win = obs.slice(0, i + 1).filter((o) => cur.t - o.t <= FALL.windowS);
      if (win.length < 2) continue;
      const refH = Math.max(...win.map((o) => height(o.box)));
      if (!collapsed(cur, refH)) continue;
      if (rapidDrop(win, refH) >= FALL.hipDropSpeed) return cur.t;
    }
    return null;
  }

  // ---------------------------------------------------------------- loop
  function track(people, t) {
    const best = people.sort((a, b) => height(b.box) * (b.box.x2 - b.box.x1) - height(a.box) * (a.box.x2 - a.box.x1))[0];
    if (!best) { if (history.length && t - history[history.length - 1].t > 1.0) history = []; return null; }
    const last = history[history.length - 1];
    if (last && (iou(last.box, best.box) < 0.05 || t < last.t)) history = [];
    history.push({ ...best, t });
    history = history.filter((o) => t - o.t <= HISTORY_S);
    return best;
  }

  function draw(people, focus, w, h) {
    canvas.width = w; canvas.height = h;
    ctx.clearRect(0, 0, w, h);
    const lw = Math.max(2, w / 260);
    for (const p of people) {
      const main = p === focus;
      ctx.strokeStyle = main ? "rgba(62,198,255,0.95)" : "rgba(62,198,255,0.45)";
      ctx.lineWidth = lw * (main ? 1.4 : 1);
      ctx.lineCap = "round";
      for (const [a, b] of SKELETON) {
        const A = p.kp[a], B = p.kp[b];
        if (A[2] < KP_CONF || B[2] < KP_CONF) continue;
        ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke();
      }
      ctx.fillStyle = "#fff";
      for (const k of p.kp) if (k[2] >= KP_CONF) { ctx.beginPath(); ctx.arc(k[0], k[1], lw * 1.3, 0, Math.PI * 2); ctx.fill(); }
      if (main && performance.now() < alertUntil) {
        ctx.strokeStyle = "#f5a524"; ctx.lineWidth = lw * 1.5;
        ctx.strokeRect(p.box.x1, p.box.y1, p.box.x2 - p.box.x1, p.box.y2 - p.box.y1);
      }
    }
  }

  function setMetric(id, v) { $(id).textContent = v; }
  async function step() {
    if (!running) return;
    const src = video;
    const w = src.videoWidth, h = src.videoHeight;
    if (!w || !h || busy) { schedule(); return; }
    busy = true;
    const t = mode === "file" ? src.currentTime : performance.now() / 1000;
    if (mode === "file" && t + 0.5 < lastVideoT) { // ornek basa sardi: yeni bir gozlem gibi basla
      history = []; votes = []; alertUntil = 0; cooldownUntil = 0; banner.classList.add("hidden");
    }
    lastVideoT = t;
    try {
      const t0 = performance.now();
      const lb = letterbox(src, w, h);
      const out = await session.run({ [session.inputNames[0]]: lb.tensor });
      const people = decode(out[session.outputNames[0]], lb);
      const ms = performance.now() - t0;
      const focus = track(people, t);
      const found = history.length >= 2 && fallMoment(history) != null;
      votes.push(found); if (votes.length > CONFIRM_N) votes.shift();
      const now = performance.now();
      if (votes.filter(Boolean).length >= CONFIRM_K && now > cooldownUntil) {
        alertUntil = now + 6000; cooldownUntil = now + 10000;
        banner.classList.remove("hidden");
      }
      if (now > alertUntil) banner.classList.add("hidden");
      draw(people, focus, w, h);
      const dt = lastT ? (now - lastT) / 1000 : 0; lastT = now;
      if (dt > 0) fpsEma = fpsEma ? fpsEma * 0.85 + (1 / dt) * 0.15 : 1 / dt;
      const ang = focus ? torsoAngle(focus) : null;
      const win = history.filter((o) => t - o.t <= FALL.windowS);
      const refH = win.length ? Math.max(...win.map((o) => height(o.box))) : 0;
      setMetric("#m-people", String(people.length));
      setMetric("#m-fps", fpsEma ? fpsEma.toFixed(1) : "—");
      setMetric("#m-ms", `${ms.toFixed(0)} ms`);
      setMetric("#m-angle", ang == null ? "—" : `${ang.toFixed(0)}°`);
      setMetric("#m-aspect", focus ? aspect(focus).toFixed(2) : "—");
      setMetric("#m-drop", win.length >= 2 ? rapidDrop(win, refH).toFixed(2) : "—");
      setMetric("#m-posture", focus ? (collapsed(focus, refH) ? L("lying / collapsed", "yatay / çökmüş") : L("upright", "dik")) : "—");
    } catch (err) {
      status.textContent = L("Error: ", "Hata: ") + (err.message || err);
      running = false;
    } finally { busy = false; }
    schedule();
  }
  function schedule() {
    if (!running) return;
    if (mode === "file" && "requestVideoFrameCallback" in video) video.requestVideoFrameCallback(() => step());
    else requestAnimationFrame(() => step());
  }

  function reset() {
    history = []; votes = []; alertUntil = 0; cooldownUntil = 0; fpsEma = 0; lastT = 0; lastVideoT = 0;
    banner.classList.add("hidden");
  }
  function stopSource() {
    running = false;
    const s = video.srcObject;
    if (s) { s.getTracks().forEach((tr) => tr.stop()); video.srcObject = null; }
    video.pause();
  }

  async function startCamera() {
    stopSource(); reset();
    try {
      await loadModel();
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
      video.removeAttribute("src"); video.srcObject = stream; video.loop = false; video.muted = true;
      await video.play();
      mode = "camera"; running = true; stage.classList.add("on");
      document.body.classList.add("mirror");
      status.textContent = L("Camera on. Step back until your whole body is visible. Processing happens on this device only.",
        "Kamera açık. Tüm vücudun görünene kadar geri çekil. İşlem yalnızca bu cihazda yapılıyor.");
      schedule();
    } catch (err) {
      status.textContent = L("Could not open the camera: ", "Kamera açılamadı: ") + (err.message || err);
    }
  }
  async function startSample() {
    stopSource(); reset();
    try {
      await loadModel();
      document.body.classList.remove("mirror");
      video.srcObject = null; video.src = "./media/urfall-fall01.mp4"; video.loop = true; video.muted = true;
      video.onseeked = () => { history = []; votes = []; };
      await video.play();
      mode = "file"; running = true; stage.classList.add("on");
      status.textContent = L("Sample: UR Fall Detection Dataset, fall-01 (a consenting actor). Watch the metrics when the person falls.",
        "Örnek: UR Fall Detection Dataset, fall-01 (onamlı oyuncu). Kişi düştüğünde ölçümlere bak.");
      schedule();
    } catch (err) {
      status.textContent = L("Could not play the sample: ", "Örnek oynatılamadı: ") + (err.message || err);
    }
  }

  $("#btn-sample").onclick = startSample;
  $("#btn-camera").onclick = startCamera;
  $("#btn-stop").onclick = () => { stopSource(); status.textContent = L("Stopped.", "Durduruldu."); };
  $("#lang").href = LANG === "tr" ? "?lang=en" : "?lang=tr";
  $("#lang").textContent = LANG === "tr" ? "EN" : "TR";
  $("#back").href = LANG === "tr" ? "../" : "../en/";
})();
