// Main page: webcam -> /ws/sign (keypoints, recording, result) and mic -> /ws/speech (captions).
"use strict";

const state = {
  features: {}, signCfg: {}, camOn: false, micOn: false, speaking: false,
  transcript: [],                    // {who, text, time} for the .txt download
  results: [], finals: [],           // also read by the end-to-end tests
  segments: [],                      // full-rate segments sent by the server (tests)
  uploads: [],                       // uploaded-video results (tests)
  spoken: [],                        // everything said aloud for the signer (tests)
  signerWords: [],                   // recognised words shown in the signer panel
  signerStatus: "off", speakerStatus: "off",
  overlayMode: null,                 // "browser" (MediaPipe JS draws) | "server" (JPEG fallback)
  overlayFps: 0, overlayDelegate: null, overlayNote: "",
  uploadCfg: { max_s: 60, max_mb: 200, formats: [".mp4", ".webm", ".mov"] },
};
window.demoState = state;

// ------------------------------------------------------------------ chat
function addMessage(who, text, extra = {}) {
  $("chat-empty") && $("chat-empty").remove();
  const time = nowTime();
  const div = document.createElement("div");
  div.className = "msg " + who;
  const icon = who === "signer" ? "✋" : who === "speaker" ? "🎤" : "";
  const label = extra.label || (who === "signer" ? "Signer" : who === "speaker" ? "Speaker" : "");
  // signer = left, green; speaker = right, blue (CSS .msg.signer / .msg.speaker)
  if (who !== "system") {
    const w = document.createElement("div");
    w.className = "who";
    w.textContent = `${icon} ${label} · ${time}`;
    div.appendChild(w);
  }
  const body = document.createElement("div");
  body.className = "body";
  if (extra.letters && extra.letters.length && state.features.letter_reveal) revealLetters(body, extra.letters);
  else body.textContent = text;
  div.appendChild(body);
  if (extra.tag) {                   // e.g. "Vocabulary mode" (honest label next to the word)
    const t = document.createElement("span");
    t.className = "vocab-tag"; t.textContent = extra.tag; body.appendChild(t);
  }
  if (extra.meta) {
    const m = document.createElement("div");
    m.className = "meta"; m.textContent = extra.meta; div.appendChild(m);
  }
  $("chat").appendChild(div);
  $("chat").scrollTop = $("chat").scrollHeight;
  if (who !== "system") state.transcript.push({ who: label, text: extra.transcript || text, time, div });
  return div;
}

// B1: letters appear one by one, coloured by the model's confidence
function confColour(p) { return p >= 0.9 ? "var(--signer)" : p >= 0.7 ? "#f3d23b" : "var(--danger)"; }
function revealLetters(el, letters) {
  letters.forEach(([ch, p], i) => {
    const s = document.createElement("span");
    s.className = "letter";
    s.textContent = ch;                // spaces kept (CSS white-space: pre)
    s.style.color = confColour(p);
    s.style.animationDelay = (i * 90) + "ms";
    s.title = "confidence " + Math.round(p * 100) + "%";
    el.appendChild(s);
  });
}

// B2: "Did you mean ...?" (closest common Indian name/place, tap to accept)
async function suggestName(div, text) {
  let r;
  try { r = await (await fetch("/api/suggest?text=" + encodeURIComponent(text))).json(); } catch { return; }
  if (!r || !r.suggestion) return;
  const box = document.createElement("div");
  box.className = "suggest";
  box.append("Did you mean ");
  const b = document.createElement("b"); b.textContent = r.suggestion; box.appendChild(b);
  box.append("?");
  const yes = document.createElement("button"); yes.className = "btn small"; yes.textContent = "Yes";
  const no = document.createElement("button"); no.className = "btn small ghost"; no.textContent = "No";
  yes.onclick = () => {
    div.querySelector(".body").textContent = r.suggestion;
    const entry = state.transcript.find(e => e.div === div);
    if (entry) entry.text = r.suggestion + "  (corrected from: " + text + ")";
    box.remove();
    speakSigner(r.suggestion);
  };
  no.onclick = () => box.remove();
  box.append(yes, no);
  div.appendChild(box);
  $("chat").scrollTop = $("chat").scrollHeight;
}
window.suggestName = suggestName;

// ------------------------------------------------------------------ badge + stats
function setBadge(kind, text) {
  const b = $("badge");
  b.className = "badge " + kind;
  b.textContent = text;
}
let badgeHold = 0;                   // keep a result/warning visible for a moment
function badgeFromState(s, recS) {
  if (s === "recording") { recognisingSince = 0; setSignerStatus("recording", `Recording ${recS ? recS.toFixed(1) + " s" : ""}`); }
  else if (!recognisingSince || Date.now() - recognisingSince > 20000) setSignerStatus("waiting");
  if (Date.now() < badgeHold) return;
  if (s === "recording") setBadge("recording", `● Recording ${recS ? recS.toFixed(1) + " s" : ""}`);
  else setBadge("idle", "Raise your hands to fingerspell");
}

// ------------------------------------------------------------------ the two status lines
// Signer:  Waiting / Recording / Recognising   (Camera off when the camera is stopped)
// Speaker: Listening / Transcribing            (Mic off when the microphone is stopped)
const SIGNER_TEXT = { off: "Camera off", waiting: "Waiting", recording: "Recording", recognising: "Recognising" };
const SPEAKER_TEXT = { off: "Mic off", listening: "Listening", transcribing: "Transcribing" };
let recognisingSince = 0;            // a word is being recognised (from the end of recording to the result)
function setSignerStatus(kind, text) {
  state.signerStatus = kind;
  $("signer-status").className = "status " + kind;
  $("signer-status-text").textContent = text || SIGNER_TEXT[kind];
}
function startRecognising(text) { recognisingSince = Date.now(); setSignerStatus("recognising", text); }
function stopRecognising() { recognisingSince = 0; setSignerStatus(state.camOn ? "waiting" : "off"); }
function setSpeakerStatus(kind) {
  state.speakerStatus = kind;
  $("speaker-status").className = "status " + kind;
  $("speaker-status-text").textContent = SPEAKER_TEXT[kind];
}

// ------------------------------------------------------------------ signer panel: recognised words
function addSignerWord(text, source) {
  const box = $("signer-words");
  box.querySelectorAll(".words-empty, .note").forEach(e => e.remove());
  box.querySelectorAll(".word").forEach(e => e.classList.add("old"));
  const w = document.createElement("span");
  w.className = "word"; w.textContent = text;
  if (source) { const s = document.createElement("span"); s.className = "src"; s.textContent = source; w.appendChild(s); }
  box.prepend(w);                    // newest first
  while (box.querySelectorAll(".word").length > 8) box.lastElementChild.remove();
  state.signerWords.push({ text, source });
  $("btn-speak-again").disabled = false;
}
function addSignerNote(text) {
  const box = $("signer-words");
  box.querySelectorAll(".words-empty, .note").forEach(e => e.remove());
  const n = document.createElement("span");
  n.className = "note"; n.textContent = text;
  box.prepend(n);
}
$("btn-speak-again").onclick = () => {
  const last = state.signerWords[state.signerWords.length - 1];
  if (last) speakSigner(last.text);
};

// ------------------------------------------------------------------ results (live, full-rate, video)
// In vocabulary mode the closest list word is shown and spoken, with the raw model output
// next to it and an explicit "Vocabulary mode" label (it is not the model's own spelling).
function resultText(m) { return m.vocab && m.vocab.word ? m.vocab.word : m.text; }
function addResultMessage(m, label, extraMeta) {
  const conf = `confidence ${Math.round(m.confidence * 100)}%`;
  addSignerWord(resultText(m), label === "Signer" ? "" : label.replace(/^Signer /, ""));
  if (m.vocab && m.vocab.word) {
    return addMessage("signer", m.vocab.word, { label, tag: "Vocabulary mode",
      meta: `raw prediction: ${m.text} · ${m.vocab.distance} edit(s) · ${conf} · ${extraMeta}`,
      transcript: `${m.vocab.word}  [Vocabulary mode; raw prediction: ${m.text}]` });
  }
  return addMessage("signer", m.text, { label, letters: m.letters, meta: `${conf} · ${extraMeta}` });
}

// ------------------------------------------------------------------ camera + sign socket
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const grab = document.createElement("canvas");
grab.width = 640; grab.height = 480;
const gctx = grab.getContext("2d");
let camStream = null, sendTimer = null, lastKp = null;

const signSock = new ReconnectingSocket("/ws/sign", {
  onStatus: ok => { $("conn-sign").className = "chip " + (ok ? "on" : "off");
                    if (ok) { sendSignConfig();        // settings survive a reconnect
                              if (state.camOn) reportCamera(); }
                    if (!ok && state.camOn) showBanner("Connection to the server lost – reconnecting…");
                    else if (ok) showBanner(""); },
  onMessage: onSignMessage,
});

const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                    [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const POSE_EDGES = [[0,1],[0,2],[2,4],[1,3],[3,5]];   // shoulders, elbows, wrists (indices in our 12)

function drawOverlay(m) { drawSkeleton(overlay, ctx, video, m); }

function drawSkeleton(overlay, ctx, video, m) {
  const W = overlay.width = overlay.clientWidth, H = overlay.height = overlay.clientHeight;
  ctx.clearRect(0, 0, W, H);
  if (!m) return;
  // the video is letter-boxed (object-fit: contain): map image fractions to the drawn area
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const s = Math.min(W / vw, H / vh), dw = vw * s, dh = vh * s, ox = (W - dw) / 2, oy = (H - dh) / 2;
  const P = p => [ox + p[0] * dw, oy + p[1] * dh];
  const lines = (pts, edges, colour, width) => {
    ctx.strokeStyle = colour; ctx.lineWidth = width;
    for (const [a, b] of edges) { const A = P(pts[a]), B = P(pts[b]);
      ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke(); }
  };
  if (m.pose) lines(m.pose, POSE_EDGES, "rgba(255,255,255,.5)", 2);
  for (const [pts, col] of [[m.l, "#2fbf88"], [m.r, "#4f8cff"]]) {
    if (!pts) continue;
    lines(pts, HAND_EDGES, col, 3);
    ctx.fillStyle = "#fff";
    for (const p of pts) { const [x, y] = P(p); ctx.beginPath(); ctx.arc(x, y, 3, 0, 7); ctx.fill(); }
  }
}

function onSignMessage(m) {
  if (m.type === "frame") {
    if (m.state === "recording") { state.sawRecording = true; if (fullRateOn()) pinRecorder(m.rec_s); }
    badgeFromState(m.state, m.rec_s);
    if (m.source === "browser") {          // the browser drew the points already (browserLoop)
      $("stats").textContent = `overlay ${state.overlayFps.toFixed(0)} fps in the browser (${state.overlayDelegate})` +
        " · recognition: full 30 fps on the server";
    } else {
      lastKp = m;
      drawOverlay(m);
      showOverlayFps(m.fps, "server");
      $("stats").textContent = `${m.fps.toFixed(1)} fps overlay · MediaPipe ${m.proc_ms} ms · dropped ${m.dropped}` +
        (fullRateOn() ? " · recognition: full 30 fps" : " · recognition: overlay frames");
    }
    updateQuality(m.quality);
  } else if (m.type === "segment") {
    startRecognising();
    m.received = performance.now();
    state.segments.push(m);
    uploadSegment(m);
  } else if (m.type === "status" && m.state === "recognising") {
    if (manualRec) { manualRec = false; $("btn-rec").textContent = "● Record sign"; $("btn-rec").classList.remove("stop"); }
    setBadge("recognising", "Recognising…"); badgeHold = Date.now() + 3000;
    startRecognising();
  } else if (m.type === "result") {
    if (m.mode === "live_fps_fallback") {     // delay counts from the end of the word, not the fallback
      const seg = state.segments.find(s => s.id === m.id);
      if (seg) m.latency_ms = Math.round(performance.now() - seg.received);
    }
    state.results.push(m);
    stopRecognising();
    badgeHold = Date.now() + 1500;
    const frames = m.mode === "full_rate" ? ` · ${m.frames_video} video frames (live stream: ${m.frames_live})`
                                          : ` · ${m.frames_live} live frames`;
    $("latency").textContent = `sign → text ${m.latency_ms} ms${frames}`;
    if (m.empty) {
      const msg = m.message || "Please sign again slowly";
      setBadge("warn", msg);
      addSignerNote(msg);
      addMessage("system", msg);
      return;
    }
    const shown = resultText(m);
    setBadge("result", "✓ " + shown + (m.vocab ? " (vocabulary)" : ""));
    const div = addResultMessage(m, "Signer", `${m.duration}s`);
    if (!m.vocab && state.features.name_correction && window.suggestName) window.suggestName(div, m.text);
    speakSigner(shown);
  } else if (m.type === "ignored") {
    // too short to be a word: nothing to show
    unpinRecorder();
    stopRecognising();
  } else if (m.type === "error") {
    showBanner("Server: " + m.message);
    setTimeout(() => showBanner(""), 5000);
  }
}

// Webcam: ask for 1280x720 at 30 fps (more pixels per finger when the signer stands back);
// "ideal" = the browser gives the closest the camera can do. If even that fails (old camera,
// strict driver), fall back to 640x480, then to anything. The real size is logged.
const CAM_TRIES = [
  { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
  { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
  true,
];
async function openCamera() {
  let lastErr;
  for (const v of CAM_TRIES) {
    try { return await navigator.mediaDevices.getUserMedia({ video: v, audio: false }); }
    catch (e) {
      lastErr = e;
      if (e.name === "NotAllowedError" || e.name === "NotFoundError") throw e;   // retrying won't help
    }
  }
  throw lastErr;
}

function reportCamera() {
  const st = camStream && camStream.getVideoTracks()[0] ? camStream.getVideoTracks()[0].getSettings() : {};
  state.camera = { width: st.width, height: st.height, fps: st.frameRate };
  console.log("webcam:", state.camera);
  if (signSock.ready) signSock.send(JSON.stringify({ type: "camera", ...state.camera,
    asked_width: 1280, asked_height: 720, asked_fps: 30 }));
}

async function startCamera() {
  try {
    camStream = await openCamera();
  } catch (e) {
    showBanner(e.name === "NotAllowedError" ? "Camera permission was refused. Allow the camera in the address bar, then press Start camera. (Backup: the test-clips page.)"
             : e.name === "NotFoundError" ? "No camera found. Use the test-clips page instead (link at the top right)."
             : "Camera error: " + e.message);
    return;
  }
  video.srcObject = camStream;
  $("cam-placeholder").classList.add("hidden");
  state.camOn = true;
  reportCamera();
  setSignerStatus("waiting");
  $("btn-cam").textContent = "Stop camera"; $("btn-cam").classList.add("stop");
  signSock.open();
  if (fullRateOn()) Recorder.start(camStream);
  chooseOverlay();
}

// ------------------------------------------------------------------ webcam overlay
// Default: the BROWSER runs MediaPipe Tasks for JS (static/browser_pose.js) on every camera
// frame and draws the skeleton at once (no round trip, no lag); only its landmarks go to the
// server (~20/s) for the automatic start/stop. Recognition is unchanged: the 30 fps
// recording + Python Holistic on the server. Fallback ("server" mode): small JPEG frames to
// the server, which draws the overlay from Python MediaPipe (the old path, slower).
// Browser mode needs full-rate recognition: the low-fps path would recognise the overlay
// keypoints, and those must come from the server's Holistic.
async function chooseOverlay() {
  let mode = "server", note = "";
  if (state.signCfg.browser_overlay !== false && fullRateOn()) {
    // while the models load (a few seconds) the server overlay already runs, so the automatic
    // start works from the first second; loading is given up after 20 s
    if (!BrowserPose.info.ready) { startServerOverlay(); showOverlayNote("Loading hand tracking…"); }
    const timeout = new Promise(res => setTimeout(() => res("timeout"), 20000));
    const ok = await Promise.race([BrowserPose.init({ poseEvery: state.signCfg.browser_pose_every || 3 }), timeout]);
    if (ok === true && BrowserPose.info.ready) mode = "browser";      // ready = false after a failure
    else note = "Hand tracking in the browser is not available (" +
                (ok === "timeout" ? "loading took too long" : BrowserPose.info.error || "no models") +
                ") – the slower server overlay is used. Recognition is not affected.";
  }
  if (!state.camOn) return;
  // Firefox runs the browser hand tracking much slower than Chrome (WebGL/wasm): say so
  if (/firefox/i.test(navigator.userAgent)) note = ("Use Chrome for smooth hand tracking. " + note).trim();
  state.overlayMode = mode;
  state.overlayDelegate = BrowserPose.info.delegate;
  showOverlayNote(note);
  clearInterval(sendTimer); sendTimer = null;
  const id = ++loopId;                                  // an older loop stops by itself
  if (mode === "browser") {
    // a word being recorded across the switch is unreliable (the page froze for the GPU
    // warm-up and the landmarks come from another tracker): drop it, start fresh
    // (never a manual recording: the person pressed Record on purpose)
    if (!manualRec) {
      if (signSock.ready) signSock.send(JSON.stringify({ type: "reset" }));
      unpinRecorder();
    }
    drawOverlay(null);
    requestAnimationFrame(() => browserLoop(id));
  } else {
    startServerOverlay();
  }
}

function startServerOverlay() {
  clearInterval(sendTimer);
  state.overlayMode = "server";
  sendTimer = setInterval(sendFrame, 1000 / 20);      // ~20 fps JPEG frames (overlay + start/stop)
}

function showOverlayNote(text) {
  state.overlayNote = text;
  $("overlay-note").textContent = text;
  $("overlay-note").classList.toggle("hidden", !text);
}

function showOverlayFps(fps, where) {
  state.overlayFps = fps;
  $("overlay-fps").textContent = `${fps.toFixed(0)} fps · ${where}`;
  $("overlay-fps").classList.toggle("hidden", !state.camOn);
}

let lastKpSent = 0, lastDetect = 0, loopId = 0;
function browserLoop(id) {
  if (id !== loopId || !state.camOn || state.overlayMode !== "browser") return;
  let m = null;
  try { m = BrowserPose.detect(video); }
  catch (e) { console.warn("browser tracking failed, switching to the server overlay", e);
              BrowserPose.info.ready = false; BrowserPose.info.error = String(e && e.message || e);
              chooseOverlay(); return; }
  if (BrowserPose.info.tooSlow) {          // e.g. no usable GPU: the page would stutter
    BrowserPose.info.ready = false;
    BrowserPose.info.error = `too slow here: ${BrowserPose.info.ms.toFixed(0)} ms per frame`;
    chooseOverlay(); return;
  }
  if (m) {
    lastKp = m;
    drawOverlay(m);
    if (lastDetect) {                     // smoothed frames per second of the overlay itself
      const inst = 1000 / Math.max(1, m.t - lastDetect);
      state.overlayFps = state.overlayFps ? 0.9 * state.overlayFps + 0.1 * inst : inst;
    }
    lastDetect = m.t;
    showOverlayFps(state.overlayFps, `browser ${state.overlayDelegate}`);
    // landmarks for the start/stop state machine, at the rate the JPEG stream had
    const every = 1000 / (state.signCfg.browser_kp_fps || 20);
    if (m.t - lastKpSent >= every - 2 && signSock.ready && signSock.buffered < 100000) {
      lastKpSent = m.t;
      signSock.send(JSON.stringify({ type: "kp", t: m.t, w: video.videoWidth, h: video.videoHeight,
                                     l: m.l, r: m.r, pose: m.pose }));
    }
  }
  requestAnimationFrame(() => browserLoop(id));
}

// ------------------------------------------------------------------ full-frame-rate recording
// The camera is recorded at its full frame rate (30 fps) with MediaRecorder (webm) the
// whole time. A recorder's file is only readable from its start, so a new recorder starts
// every recorder_period_s and the two newest are kept (rolling buffer, ~2 encoders). When
// the server says a word ended (t0..t1, browser clock), the recorder that started before
// t0 - pad uploads its file with the time range; the server runs MediaPipe on EVERY frame
// of that range. The recorder covering a word in progress is "pinned" (not stopped).
const Recorder = {
  list: [], timer: null, stream: null,
  mime: ["video/webm;codecs=vp8", "video/webm;codecs=vp9", "video/webm"]
          .find(t => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || null,
  get supported() { return !!this.mime; },
  start(stream) {
    if (!this.supported) return;
    this.stopAll();
    this.stream = stream;
    this.spawn();
    this.timer = setInterval(() => this.tick(), 1000 * (state.signCfg.recorder_period_s || 5));
  },
  spawn() {
    const r = { chunks: [], t0: null, pinned: 0, waiting: [] };
    try {
      r.mr = new MediaRecorder(this.stream, { mimeType: this.mime,
                               videoBitsPerSecond: state.signCfg.recorder_bitrate || 2500000 });
    } catch (e) { console.warn("MediaRecorder failed", e); return; }
    r.mr.ondataavailable = e => { if (e.data && e.data.size) r.chunks.push(e.data);
                                  r.waiting.splice(0).forEach(f => f()); };
    r.mr.onstart = () => { r.t0 = performance.now() / 1000; };
    r.mr.start();                     // no timeslice: data only when we ask (requestData)
    this.list.push(r);
  },
  tick() {
    this.spawn();
    const free = this.list.filter(r => !r.pinned);
    while (free.length > 2) this.drop(free.shift());
  },
  drop(r) {
    try { if (r.mr.state !== "inactive") r.mr.stop(); } catch (e) {}
    this.list = this.list.filter(x => x !== r);
  },
  stopAll() { clearInterval(this.timer); this.timer = null; [...this.list].forEach(r => this.drop(r)); },
  // the newest recorder that started before time t (seconds, performance clock)
  pick(t) {
    const started = this.list.filter(r => r.t0 !== null);
    const ok = started.filter(r => r.t0 <= t);
    if (ok.length) return ok.reduce((a, b) => (a.t0 > b.t0 ? a : b));
    return started.length ? started.reduce((a, b) => (a.t0 < b.t0 ? a : b)) : null;
  },
  // everything this recorder has recorded so far, as one webm file
  async blob(r) {
    await new Promise(res => { r.waiting.push(res); setTimeout(res, 2000);
                               try { r.mr.requestData(); } catch (e) { res(); } });
    return new Blob(r.chunks, { type: "video/webm" });
  },
};
window.Recorder = Recorder;
let pinnedRec = null;
function pinRecorder(recS) {
  if (pinnedRec || !Recorder.list.length) return;
  const pad = state.signCfg.pad_before_s || 0;
  pinnedRec = Recorder.pick(performance.now() / 1000 - (recS || 0) - 1.0 - pad);
  if (pinnedRec) pinnedRec.pinned++;
}
function unpinRecorder() { if (pinnedRec) { pinnedRec.pinned--; pinnedRec = null; } }

function fullRateOn() {
  const o = localStorage.getItem("fullRate");
  const on = o === null ? state.signCfg.full_rate !== false : o === "1";
  return on && Recorder.supported;
}
function vocabOn() { return !!state.features.vocab_mode && localStorage.getItem("vocabMode") === "1"; }

async function uploadSegment(m) {
  const t = performance.now();
  const pad = m.pad_before || 0, padAfter = m.pad_after || 0;
  let r = pinnedRec && pinnedRec.t0 !== null && pinnedRec.t0 <= m.t0 - pad ? pinnedRec : Recorder.pick(m.t0 - pad);
  try {
    if (!r) throw new Error("no recording available");
    const blob = await Recorder.blob(r);
    const q = new URLSearchParams({ t0: Math.max(0, m.t0 - pad - r.t0).toFixed(3),
                                    t1: (m.t1 + padAfter - r.t0).toFixed(3), vocab: vocabOn() ? 1 : 0,
                                    frames_live: m.frames_live, duration: m.duration, reason: m.reason });
    // browser overlay: there are no server keypoints to fall back on, so wait longer
    const limit = state.overlayMode === "browser" ? (state.signCfg.full_rate_timeout_browser_s || 30)
                                                  : (state.signCfg.full_rate_timeout_s || 10);
    q.set("timeout_s", limit);
    const ctl = new AbortController();         // safety net; the server stops itself earlier
    const timer = setTimeout(() => ctl.abort(), 1000 * (limit + 8));
    const resp = await fetch("/api/recognize_segment?" + q, { method: "POST", body: blob, signal: ctl.signal,
                                                              headers: { "Content-Type": "video/webm" } })
                       .finally(() => clearTimeout(timer));
    const res = await resp.json();
    if (!resp.ok || res.error) throw new Error(res.error || ("HTTP " + resp.status));
    res.latency_ms = Math.round(performance.now() - t);
    res.upload_kb = Math.round(blob.size / 1024);
    onSignMessage(res);
  } catch (e) {
    console.warn("full-rate recognition failed, using the live frames:", e);
    signSock.send(JSON.stringify({ type: "fallback", id: m.id }));
    showBanner((e.message === "timeout" ? "Full-frame-rate recognition took too long (busy CPU)"
                : "Full-frame-rate recognition failed (" + e.message + ")") +
               (state.overlayMode === "browser" ? ". Please sign again." : ": used the live frames instead."), "info");
    setTimeout(() => showBanner(""), 5000);
  } finally {
    unpinRecorder();
  }
}

let encoding = false;
function sendFrame() {
  if (!state.camOn || !signSock.ready || encoding || video.readyState < 2) return;
  if (signSock.buffered > 200000) return;      // network backed up: skip (no lag build-up)
  encoding = true;
  const t = performance.now();
  // keep the camera's real aspect ratio (a 16:9 webcam must not be squashed into 4:3)
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const gw = Math.min(state.signCfg.overlay_width || 480, vw), gh = Math.round(gw * vh / vw);
  if (grab.width !== gw || grab.height !== gh) { grab.width = gw; grab.height = gh; }
  gctx.drawImage(video, 0, 0, grab.width, grab.height);
  grab.toBlob(blob => {
    encoding = false;
    if (!blob || state.overlayMode !== "server") return;   // switched to the browser overlay meanwhile
    blob.arrayBuffer().then(buf => {
      const out = new Uint8Array(8 + buf.byteLength);
      new DataView(out.buffer).setFloat64(0, t, true);
      out.set(new Uint8Array(buf), 8);
      signSock.send(out.buffer);
    });
  }, "image/jpeg", 0.7);
}

function stopCamera() {
  clearInterval(sendTimer); sendTimer = null;
  state.overlayMode = null; lastDetect = 0; state.overlayFps = 0;
  $("overlay-fps").classList.add("hidden"); showOverlayNote("");
  Recorder.stopAll(); unpinRecorder();
  if (camStream) camStream.getTracks().forEach(t => t.stop());
  camStream = null; state.camOn = false;
  signSock.close();
  video.srcObject = null;
  drawOverlay(null);
  $("cam-placeholder").classList.remove("hidden");
  $("btn-cam").textContent = "Start camera"; $("btn-cam").classList.remove("stop");
  setBadge("idle", "Camera is off");
  setSignerStatus("off");
}

// ------------------------------------------------------------------ speaking the signer's words
function speakSigner(text) {
  state.spoken.push(text);
  Speech.speak(text,
    () => { state.speaking = true; speechSock.send(JSON.stringify({ type: "mute", value: true })); },
    () => { setTimeout(() => { state.speaking = false;
                               speechSock.send(JSON.stringify({ type: "mute", value: false })); }, 300); });
  // mute right away too (the start event can come late)
  state.speaking = true;
  speechSock.send(JSON.stringify({ type: "mute", value: true }));
}
window.speakSigner = speakSigner;

// ------------------------------------------------------------------ microphone + speech socket
let audioCtx = null, micStream = null, workletNode = null, partialEl = null;

const speechSock = new ReconnectingSocket("/ws/speech", {
  onStatus: ok => { $("conn-speech").className = "chip " + (ok ? "on" : "off"); },
  onMessage: onSpeechMessage,
});

const finished = new Set();
// The bottom caption bar and the speaker panel show ONLY the speaker's words
// (grey italic partial text first, then the final text).
function setCaption(text, kind) {
  for (const c of [$("caption"), $("speaker-live")]) {
    c.innerHTML = "";
    const s = document.createElement("span");
    s.className = kind + (kind === "final" ? " fade" : ""); s.textContent = text;
    c.appendChild(s);
  }
}
function onSpeechMessage(m) {
  if (m.type === "speech_start") {
    setSpeakerStatus("transcribing");
    setCaption("…", "partial");
  } else if (m.type === "partial") {
    if (!finished.has(m.id)) { setSpeakerStatus("transcribing"); setCaption(m.text, "partial"); }
  } else if (m.type === "final") {
    finished.add(m.id);
    if (state.micOn) setSpeakerStatus("listening");
    state.finals.push(m);
    $("latency").textContent = `speech → caption ${m.latency_ms} ms (${m.audio_s}s audio)`;
    if (!m.text) return;
    setCaption(m.text, "final");
    addMessage("speaker", m.text, { meta: m.language === "hi" ? "Hindi" : "" });
  } else if (m.type === "error") {
    showBanner(m.message);
  }
}

async function startMic() {
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (e) {
    showBanner(e.name === "NotAllowedError" ? "Microphone permission was refused. Allow it in the address bar, then press Start mic."
             : e.name === "NotFoundError" ? "No microphone found." : "Microphone error: " + e.message);
    return;
  }
  try {
    audioCtx = new AudioContext({ sampleRate: 16000 });         // the browser resamples to 16 kHz
    await audioCtx.audioWorklet.addModule("/static/mic-worklet.js");
    const src = audioCtx.createMediaStreamSource(micStream);
    workletNode = new AudioWorkletNode(audioCtx, "mic-chunker");
    workletNode.port.onmessage = e => {
      if (state.speaking) return;                                  // never caption our own voice
      const f = e.data, pcm = new Int16Array(f.length);
      for (let i = 0; i < f.length; i++) pcm[i] = Math.max(-1, Math.min(1, f[i])) * 32767;
      speechSock.send(pcm.buffer);
    };
    src.connect(workletNode);
    // Chrome may keep the audio "suspended" until the first click: resume() then, too
    Speech.onUnlock.push(() => audioCtx && audioCtx.state === "suspended" && audioCtx.resume());
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    setTimeout(() => { if (audioCtx && audioCtx.state === "suspended" && !Speech.unlocked)
      showBanner("Click anywhere on the page to start the microphone.", "info"); }, 1500);
    audioCtx.onstatechange = () => { if (audioCtx && audioCtx.state === "running") showBanner(""); };
  } catch (e) {
    showBanner("Audio setup failed: " + e.message);
    return;
  }
  speechSock.open();
  state.micOn = true;
  setSpeakerStatus("listening");
  $("btn-mic").textContent = "Stop mic"; $("btn-mic").classList.add("stop");
}

function stopMic() {
  if (micStream) micStream.getTracks().forEach(t => t.stop());
  if (audioCtx) audioCtx.close();
  micStream = null; audioCtx = null; state.micOn = false;
  setSpeakerStatus("off");
  speechSock.close();
  $("btn-mic").textContent = "Start mic"; $("btn-mic").classList.remove("stop");
}

// ------------------------------------------------------------------ quality meter (B4)
// q = share of the last 30 processed frames with a hand (from the server).
// Brightness is measured here on a tiny copy of the frame. Warning after 3 s of low values.
const tiny = document.createElement("canvas"); tiny.width = 32; tiny.height = 24;
const tctx = tiny.getContext("2d", { willReadFrequently: true });
let lowSince = 0, lastBright = 128, brightAt = 0;
function brightness() {
  if (Date.now() - brightAt < 500 || video.readyState < 2) return lastBright;
  brightAt = Date.now();
  // centre half of the frame only (black borders / background should not count)
  const vw = video.videoWidth, vh = video.videoHeight;
  tctx.drawImage(video, vw / 4, vh / 4, vw / 2, vh / 2, 0, 0, 32, 24);
  const d = tctx.getImageData(0, 0, 32, 24).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  lastBright = sum / (d.length / 4);
  return lastBright;
}
function updateQuality(q) {
  if (!state.features.quality_meter) return;
  $("quality").classList.remove("hidden");
  $("quality-bar").style.width = Math.round(q * 100) + "%";
  $("quality-bar").style.background = q > 0.6 ? "var(--signer)" : q > 0.3 ? "#f3d23b" : "var(--danger)";
  const dark = brightness() < 60;
  const poor = dark || (q < 0.3 && lastKp && lastKp.pose);       // body seen, hands rarely
  if (poor) { if (!lowSince) lowSince = Date.now(); } else lowSince = 0;
  const show = lowSince && Date.now() - lowSince > 3000;
  $("quality-warn").textContent = dark ? "Too dark – move to better light"
                                       : "Hands not tracked well – move to better light, show both hands";
  $("quality-warn").classList.toggle("hidden", !show);
  state.qualityWarning = !!show;
}

// ------------------------------------------------------------------ backup buttons
let manualRec = false;
$("btn-rec").onclick = () => {
  if (!state.camOn) { showBanner("Start the camera first.", "info"); return; }
  manualRec = !manualRec;
  signSock.send(JSON.stringify({ type: manualRec ? "rec_start" : "rec_stop" }));
  $("btn-rec").textContent = manualRec ? "■ Stop recording" : "● Record sign";
  $("btn-rec").classList.toggle("stop", manualRec);
};
function ptt(down) {
  if (!state.micOn) { if (down) showBanner("Start the mic first.", "info"); return; }
  speechSock.send(JSON.stringify({ type: "ptt", value: down }));
  $("btn-ptt").classList.toggle("stop", down);
}
$("btn-ptt").addEventListener("pointerdown", () => ptt(true));
$("btn-ptt").addEventListener("pointerup", () => ptt(false));
$("btn-ptt").addEventListener("pointerleave", e => { if (e.buttons) ptt(false); });

// ------------------------------------------------------------------ B3: quick phrases for the signer
const QUICK = ["Hello", "Thank you", "Yes", "No", "Please repeat", "I am deaf, please speak clearly"];
function setupQuick() {
  if (!state.features.quick_phrases) return;
  const box = $("quick");
  box.classList.remove("hidden");
  QUICK.forEach(t => {
    const b = document.createElement("button");
    b.className = "btn ghost small quick-btn";
    b.textContent = t;
    b.onclick = () => { addMessage("signer", t, { meta: "quick phrase" }); speakSigner(t); };
    box.appendChild(b);
  });
}

// ------------------------------------------------------------------ B5: download the transcript
function downloadTranscript() {
  const lines = ["Two-way ISL Conversation – transcript", new Date().toString(), ""]
    .concat(state.transcript.map(e => `[${e.time}] ${e.who}: ${e.text}`));
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "conversation_" + new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-") + ".txt";
  document.body.appendChild(a); a.click(); a.remove();
}
function setupDownload() {
  if (!state.features.transcript_download) return;
  $("btn-download").classList.remove("hidden");
  $("btn-download").onclick = downloadTranscript;
}

// ------------------------------------------------------------------ B6: settings panel
const SLIDERS = [  // key, label, min, max, step
  ["start_frames", "Frames with raised hand to start", 2, 15, 1],
  ["stop_lost_s", "Stop after hands down (s)", 0.3, 2, 0.1],
  ["still_s", "Stop after hands still (s)", 0.5, 3, 0.1],
  ["max_s", "Longest recording (s)", 3, 15, 0.5],
];
function signOverrides() { try { return JSON.parse(localStorage.getItem("signCfg") || "{}"); } catch { return {}; } }
function sendSignConfig() {
  signSock.send(JSON.stringify({ type: "config", sign: signOverrides(), full_rate: fullRateOn(), vocab: vocabOn() }));
  $("vocab-chip").classList.toggle("hidden", !vocabOn());
}
function applyLook() {
  document.body.classList.toggle("light", localStorage.getItem("theme") === "light");
  const size = localStorage.getItem("captionSize");
  if (size) document.documentElement.style.setProperty("--caption-size", size + "px");
}
// top bar: which sign model is active (+ LM / TTA), and the speech engine
function showModelInfo(h) {
  state.health = h;
  const extras = [h.lm ? "LM" : "", h.tta && h.tta.length > 1 ? "TTA" : ""].filter(Boolean).join("+");
  $("model-info").textContent = `${h.model_label || "Model"}${extras ? " · " + extras : ""} · ${(h.stt || "no STT").replace("faster-whisper", "Whisper")}`;
  $("model-info").title = `Sign model: ${h.model} (epoch ${h.model_epoch}; spelling LM ${h.lm ? "on" : "off"}; ` +
    `speeds ${(h.tta || [1]).join("/")}) · Speech: ${h.stt} · VAD: ${h.vad} · all offline`;
}
async function refreshModelInfo() {
  try { showModelInfo(await (await fetch("/api/health")).json()); } catch (e) {}
}

function setupSettings() {
  applyLook();
  if (!state.features.settings_panel) return;
  const btn = $("btn-settings"), panel = $("settings");
  btn.classList.remove("hidden");
  btn.onclick = () => { panel.classList.toggle("hidden"); if (!panel.classList.contains("hidden")) build(); };
  function row(label, el) { const l = document.createElement("label"); l.textContent = label; panel.append(l, el); return el; }
  function checkRow(label, checked) {
    const l = document.createElement("label"); l.className = "check";
    const c = document.createElement("input"); c.type = "checkbox"; c.checked = checked;
    l.append(c, label); panel.append(l); return c;
  }
  function build() {
    panel.innerHTML = "<h3 style='margin:0'>Settings</h3>";
    const voice = row("Voice", document.createElement("select"));
    const vs = Speech.loadVoices();
    voice.innerHTML = "<option value=''>Automatic (en-IN if available)</option>" +
      vs.map(v => `<option>${v.name.replace(/</g, "")}</option>`).join("");
    voice.value = Speech.voiceName;
    voice.onchange = () => { Speech.voiceName = voice.value; localStorage.setItem("voice", voice.value); };
    if (!vs.length) voice.title = "No browser voices: the server voice (pyttsx3) is used";
    const mk = (min, max, step, val) => { const r = document.createElement("input"); r.type = "range";
      r.min = min; r.max = max; r.step = step; r.value = val; return r; };
    const rate = row(`Speech rate (${Speech.rate})`, mk(0.5, 1.5, 0.05, Speech.rate));
    rate.oninput = () => { Speech.rate = +rate.value; localStorage.setItem("rate", rate.value);
                           rate.previousSibling.textContent = `Speech rate (${rate.value})`; };
    const cs = +(localStorage.getItem("captionSize") || 40);
    const cap = row(`Caption size (${cs}px)`, mk(24, 72, 2, cs));
    cap.oninput = () => { localStorage.setItem("captionSize", cap.value); applyLook();
                          cap.previousSibling.textContent = `Caption size (${cap.value}px)`; };
    const theme = row("Theme", document.createElement("select"));
    theme.innerHTML = "<option value='dark'>Dark</option><option value='light'>Light</option>";
    theme.value = localStorage.getItem("theme") || "dark";
    theme.onchange = () => { localStorage.setItem("theme", theme.value); applyLook(); };
    const o = signOverrides();
    for (const [key, label, min, max, step] of SLIDERS) {
      const val = o[key] ?? state.signCfg[key];
      const r = row(`${label}: ${val}`, mk(min, max, step, val));
      r.dataset.key = key;
      r.oninput = () => { const cur = signOverrides(); cur[key] = +r.value;
        localStorage.setItem("signCfg", JSON.stringify(cur)); r.previousSibling.textContent = `${label}: ${r.value}`;
        sendSignConfig(); };
    }
    // sign model (all installed models are loaded by the server; switching is instant)
    const msel = row("Sign model", document.createElement("select"));
    msel.id = "model-select";
    fetch("/api/models").then(r => r.json()).then(v => {
      msel.innerHTML = v.choices.map(c => `<option value="${c.key}" ${c.installed ? "" : "disabled"}>` +
        `${c.label.replace(/</g, "")}${c.installed ? "" : " (not installed)"}</option>`).join("");
      msel.value = v.active;
    }).catch(() => {});
    msel.onchange = async () => {
      const r = await fetch("/api/model", { method: "POST", headers: { "Content-Type": "application/json" },
                                            body: JSON.stringify({ key: msel.value }) });
      if (!r.ok) showBanner("Could not switch the model");
      refreshModelInfo();
    };
    // full-frame-rate recognition (on by default; off = recognise the overlay frames)
    const fr = checkRow("Full-frame-rate recognition (30 fps recording)", fullRateOn());
    if (!Recorder.supported) { fr.disabled = true; fr.parentNode.title = "This browser cannot record video (MediaRecorder)"; }
    fr.onchange = () => { localStorage.setItem("fullRate", fr.checked ? "1" : "0");
      if (state.camOn) { if (fullRateOn()) Recorder.start(camStream); else Recorder.stopAll(); chooseOverlay(); }
      sendSignConfig(); };
    if (state.features.vocab_mode) {
      const vb = checkRow("Restrict to vocabulary (Vocabulary mode)", vocabOn());
      vb.id = "vocab-toggle";
      vb.onchange = () => { localStorage.setItem("vocabMode", vb.checked ? "1" : "0"); sendSignConfig(); };
      const ta = row("Vocabulary (one word or name per line)", document.createElement("textarea"));
      ta.id = "vocab-text";
      fetch("/api/vocab").then(r => r.json()).then(v => { ta.value = (v.words || []).join("\n"); }).catch(() => {});
      const save = document.createElement("button");
      save.className = "btn small"; save.textContent = "Save list"; save.id = "vocab-save";
      const note = document.createElement("span"); note.className = "meta"; note.style.marginLeft = "8px";
      save.onclick = async () => {
        const r = await fetch("/api/vocab", { method: "POST", headers: { "Content-Type": "application/json" },
                                              body: JSON.stringify({ text: ta.value }) });
        const v = await r.json();
        if (r.ok) { ta.value = v.words.join("\n"); note.textContent = `saved (${v.words.length} words)`; }
        else note.textContent = v.detail || "could not save";
      };
      panel.append(save, note);
    }
    const reset = document.createElement("button");
    reset.className = "btn small ghost"; reset.textContent = "Reset to defaults"; reset.style.marginTop = "12px";
    reset.onclick = () => { ["voice", "rate", "captionSize", "theme", "signCfg", "fullRate", "vocabMode"].forEach(k => localStorage.removeItem(k));
      Speech.voiceName = ""; Speech.rate = 0.95; applyLook(); document.documentElement.style.removeProperty("--caption-size");
      signSock.send(JSON.stringify({ type: "config", sign: state.signCfg })); sendSignConfig();
      if (state.camOn && fullRateOn() && !Recorder.list.length) Recorder.start(camStream);
      build(); };
    panel.appendChild(reset);
  }
}

// ------------------------------------------------------------------ upload a video
// Every frame goes through the same pipeline on the server (MediaPipe -> preprocessing ->
// model); a video with several words is cut with the live hands-up / hands-down logic.
const up = { file: null, job: null, overlay: [], raf: 0, results: [] };
const upVideo = $("upload-video"), upCanvas = $("upload-overlay"), upCtx = upCanvas.getContext("2d");

function setUpload(frac, text, isError) {
  if (frac !== null) $("upload-bar").style.width = Math.round(frac * 100) + "%";
  $("upload-status").textContent = text;
  $("upload-status").classList.toggle("error", !!isError);
}
function uploadError(text, code) {
  setUpload(0, text, true);
  stopRecognising();
  addSignerNote("Video: " + text);
  state.uploads.push({ name: up.file && up.file.name, error: code || "error", message: text });
}
function closeUpload() {
  cancelAnimationFrame(up.raf);
  upVideo.pause(); upVideo.removeAttribute("src"); upVideo.load();
  $("upload-panel").classList.add("hidden");
}

function startUpload(file) {
  up.file = file; up.job = null; up.overlay = []; up.results = [];
  cancelAnimationFrame(up.raf);
  $("upload-panel").classList.remove("hidden");
  $("upload-title").textContent = "Uploaded video: " + file.name;
  $("upload-stage").classList.add("hidden");
  $("upload-results").innerHTML = "";
  $("upload-download").classList.add("hidden");
  const uc = state.uploadCfg;
  const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
  if (!uc.formats.includes(ext))
    return uploadError(`Wrong file type "${ext}": use ${uc.formats.join(", ")}.`, "wrong_format");
  if (file.size > uc.max_mb * 1048576)
    return uploadError(`The file is larger than ${uc.max_mb} MB.`, "too_large");
  setUpload(0, "Uploading…");
  startRecognising("Recognising video");
  const fd = new FormData();
  fd.append("file", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload_video?vocab=" + (vocabOn() ? 1 : 0));
  xhr.upload.onprogress = e => { if (e.lengthComputable) setUpload(0.1 * e.loaded / e.total, "Uploading…"); };
  xhr.onerror = () => uploadError("Upload failed: is the server running?", "network");
  xhr.onload = () => {
    let r = {}; try { r = JSON.parse(xhr.responseText); } catch (e) {}
    if (xhr.status !== 200) return uploadError(r.message || r.detail || ("Upload failed (" + xhr.status + ")"), r.error);
    up.job = r.job;
    pollUpload();
  };
  xhr.send(fd);
}

async function pollUpload() {
  let j;
  try { j = await (await fetch("/api/upload/" + up.job)).json(); }
  catch (e) { return uploadError("Lost the connection to the server.", "network"); }
  if (j.state === "error") return uploadError(j.message, j.error);
  if (j.state === "done") return showUploadResults(j);
  const frac = j.progress === null ? null : 0.1 + 0.85 * (j.progress || 0);
  const frames = j.frames_total ? `frame ${j.frames_done} of ${j.frames_total}` : `frame ${j.frames_done}`;
  setUpload(frac, j.state === "recognising" ? "Recognising the words…" :
                  j.state === "queued" ? "Waiting…" : `Hand tracking on every frame: ${frames}`);
  setTimeout(pollUpload, 400);
}

async function showUploadResults(j) {
  setUpload(1, "");
  stopRecognising();
  try { up.overlay = (await (await fetch(`/api/upload/${up.job}/overlay`)).json()).frames || []; } catch (e) {}
  // play the file itself; if Chrome cannot decode it (e.g. MPEG-4 Part 2), a WebM copy
  $("upload-stage").classList.remove("hidden");
  upVideo.onerror = () => { if (!upVideo.src.endsWith(".webm")) upVideo.src = `/api/upload/${up.job}/video.webm`; };
  upVideo.src = URL.createObjectURL(up.file);
  up.raf = requestAnimationFrame(drawUploadOverlay);
  const words = j.results.filter(r => !r.empty);
  const list = $("upload-results");
  j.results.forEach((r, i) => {
    const li = document.createElement("li");
    const t = document.createElement("span"); t.className = "t";
    t.textContent = ` (${r.start_s.toFixed(1)}–${r.end_s.toFixed(1)} s)`;
    li.textContent = r.empty ? "– (" + (r.message || "nothing recognised") + ")"
                   : resultText(r) + (r.vocab ? `  [Vocabulary mode; raw: ${r.text}]` : "") +
                     `  ${Math.round(r.confidence * 100)}%`;
    li.appendChild(t);
    li.onclick = () => { upVideo.currentTime = r.start_s; upVideo.play(); };
    list.appendChild(li);
  });
  // each word goes to the signer panel ("Recognised words") and the chat, then all are spoken
  for (const r of words) addResultMessage(r, "Signer (video)", `${r.start_s.toFixed(1)}–${r.end_s.toFixed(1)} s of ${up.file.name}`);
  if (words.length) {
    setUpload(1, `${words.length} word${words.length > 1 ? "s" : ""} recognised in ${j.duration_s} s of video.`);
    speakSigner(words.map(resultText).join(", "));
  } else {
    setUpload(1, "No word could be recognised in this video. Sign slower, show both hands.", true);
  }
  up.results = j.results;
  $("upload-download").classList.remove("hidden");
  state.uploads.push({ name: up.file.name, job: up.job, results: j.results, overlayFrames: up.overlay.length,
                       duration_s: j.duration_s, crop: j.crop || null });
}

function drawUploadOverlay() {
  const f = up.overlay;
  if (f.length && upVideo.readyState >= 2) {
    const t = upVideo.currentTime;
    let lo = 0, hi = f.length - 1;          // last frame with time <= t (binary search)
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (f[mid][0] <= t + 0.017) lo = mid; else hi = mid - 1; }
    const [, l, r, pose] = f[lo];
    drawSkeleton(upCanvas, upCtx, upVideo, { l, r, pose });
    state.uploadOverlayDrawn = true;
  }
  up.raf = requestAnimationFrame(drawUploadOverlay);
}

function downloadUploadResult() {
  const lines = ["Two-way ISL Conversation – uploaded video", "File: " + up.file.name, new Date().toString(), ""]
    .concat(up.results.map((r, i) => `${i + 1}. ${r.start_s.toFixed(2)}-${r.end_s.toFixed(2)} s: ` +
      (r.empty ? "(nothing recognised)" : resultText(r) + (r.vocab ? ` [Vocabulary mode; raw prediction: ${r.text}]` : "") +
       ` (confidence ${Math.round(r.confidence * 100)}%)`)));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/plain" }));
  a.download = up.file.name.replace(/\.[^.]+$/, "") + "_result.txt";
  document.body.appendChild(a); a.click(); a.remove();
}

function setupUpload() {
  if (!state.features.upload_video) return;
  $("btn-upload").classList.remove("hidden");
  $("btn-upload").onclick = () => $("upload-input").click();
  $("upload-input").onchange = e => { const f = e.target.files[0]; e.target.value = ""; if (f) startUpload(f); };
  $("upload-close").onclick = closeUpload;
  $("upload-download").onclick = downloadUploadResult;
}

// ------------------------------------------------------------------ start-up
$("btn-cam").onclick = () => state.camOn ? stopCamera() : startCamera();
$("btn-mic").onclick = () => state.micOn ? stopMic() : startMic();

async function init() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    state.features = cfg.features || {}; state.signCfg = cfg.sign || {};
    if (cfg.upload) state.uploadCfg = cfg.upload;
  } catch (e) {
    showBanner("Cannot reach the server. Is scripts/run_demo.sh running?");
  }
  try {
    const h = await (await fetch("/api/health")).json();
    if (h.stt_error) showBanner("Speech recognition unavailable: " + h.stt_error);
    showModelInfo(h);
  } catch (e) {}
  setupQuick();
  setupSettings();
  setupDownload();
  setupUpload();
  $("vocab-chip").classList.toggle("hidden", !vocabOn());
  document.dispatchEvent(new CustomEvent("demo-ready"));
  // hands-free: start both right away (the browser asks for permission the first time)
  startCamera();
  startMic();
}
window.addEventListener("error", e => { console.error(e); });
// for the end-to-end tests (same functions the server messages go through)
window.onSpeechMessage = onSpeechMessage;
window.onSignMessage = onSignMessage;
init();
