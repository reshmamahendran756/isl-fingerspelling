// Main page: webcam -> /ws/sign (keypoints, recording, result) and mic -> /ws/speech (captions).
"use strict";

const state = {
  features: {}, signCfg: {}, camOn: false, micOn: false, speaking: false,
  transcript: [],                    // {who, text, time} for the .txt download
  results: [], finals: [],           // also read by the end-to-end tests
};
window.demoState = state;

// ------------------------------------------------------------------ chat
function addMessage(who, text, extra = {}) {
  $("chat-empty") && $("chat-empty").remove();
  const time = nowTime();
  const div = document.createElement("div");
  div.className = "msg " + who;
  const icon = who === "signer" ? "✋" : who === "speaker" ? "🎤" : "";
  const label = who === "signer" ? "Signer" : who === "speaker" ? "Speaker" : "";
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
  if (extra.meta) {
    const m = document.createElement("div");
    m.className = "meta"; m.textContent = extra.meta; div.appendChild(m);
  }
  $("chat").appendChild(div);
  $("chat").scrollTop = $("chat").scrollHeight;
  if (who !== "system") state.transcript.push({ who: label, text, time, div });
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
  if (Date.now() < badgeHold) return;
  if (s === "recording") setBadge("recording", `● Recording ${recS ? recS.toFixed(1) + " s" : ""}`);
  else setBadge("idle", "Show your hands");
}

// ------------------------------------------------------------------ camera + sign socket
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const grab = document.createElement("canvas");
grab.width = 640; grab.height = 480;
const gctx = grab.getContext("2d");
let camStream = null, sendTimer = null, lastKp = null;

const signSock = new ReconnectingSocket("/ws/sign", {
  onStatus: ok => { $("conn-sign").className = "chip " + (ok ? "on" : "off");
                    if (ok) sendSignConfig();          // settings survive a reconnect
                    if (!ok && state.camOn) showBanner("Connection to the server lost – reconnecting…");
                    else if (ok) showBanner(""); },
  onMessage: onSignMessage,
});

const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                    [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const POSE_EDGES = [[0,1],[0,2],[2,4],[1,3],[3,5]];   // shoulders, elbows, wrists (indices in our 12)

function drawOverlay(m) {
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
    lastKp = m;
    if (m.state === "recording") state.sawRecording = true;
    drawOverlay(m);
    badgeFromState(m.state, m.rec_s);
    $("stats").textContent = `${m.fps.toFixed(1)} fps processed · MediaPipe ${m.proc_ms} ms · dropped ${m.dropped}`;
    updateQuality(m.quality);
  } else if (m.type === "status" && m.state === "recognising") {
    if (manualRec) { manualRec = false; $("btn-rec").textContent = "● Record sign"; $("btn-rec").classList.remove("stop"); }
    setBadge("recognising", "Recognising…"); badgeHold = Date.now() + 3000;
  } else if (m.type === "result") {
    state.results.push(m);
    badgeHold = Date.now() + 1500;
    $("latency").textContent = `sign → text ${m.latency_ms} ms`;
    if (m.empty) {
      const msg = m.message || "Please sign again slowly";
      setBadge("warn", msg);
      addMessage("system", msg);
      return;
    }
    setBadge("result", "✓ " + m.text);
    const div = addMessage("signer", m.text, { letters: m.letters,
      meta: `confidence ${Math.round(m.confidence * 100)}% · ${m.duration}s` });
    if (state.features.name_correction && window.suggestName) window.suggestName(div, m.text);
    speakSigner(m.text);
  } else if (m.type === "ignored") {
    // too short to be a word: nothing to show
  } else if (m.type === "error") {
    showBanner("Server: " + m.message);
    setTimeout(() => showBanner(""), 5000);
  }
}

async function startCamera() {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 30 }, audio: false });
  } catch (e) {
    showBanner(e.name === "NotAllowedError" ? "Camera permission was refused. Allow the camera in the address bar, then press Start camera. (Backup: the test-clips page.)"
             : e.name === "NotFoundError" ? "No camera found. Use the test-clips page instead (link at the top right)."
             : "Camera error: " + e.message);
    return;
  }
  video.srcObject = camStream;
  $("cam-placeholder").classList.add("hidden");
  state.camOn = true;
  $("btn-cam").textContent = "Stop camera"; $("btn-cam").classList.add("stop");
  signSock.open();
  const interval = 1000 / 20;        // ~20 fps
  sendTimer = setInterval(sendFrame, interval);
}

let encoding = false;
function sendFrame() {
  if (!state.camOn || !signSock.ready || encoding || video.readyState < 2) return;
  if (signSock.buffered > 200000) return;      // network backed up: skip (no lag build-up)
  encoding = true;
  const t = performance.now();
  // keep the camera's real aspect ratio (a 16:9 webcam must not be squashed into 4:3)
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const gw = Math.min(640, vw), gh = Math.round(gw * vh / vw);
  if (grab.width !== gw || grab.height !== gh) { grab.width = gw; grab.height = gh; }
  gctx.drawImage(video, 0, 0, grab.width, grab.height);
  grab.toBlob(blob => {
    encoding = false;
    if (!blob) return;
    blob.arrayBuffer().then(buf => {
      const out = new Uint8Array(8 + buf.byteLength);
      new DataView(out.buffer).setFloat64(0, t, true);
      out.set(new Uint8Array(buf), 8);
      signSock.send(out.buffer);
    });
  }, "image/jpeg", 0.7);
}

function stopCamera() {
  clearInterval(sendTimer);
  if (camStream) camStream.getTracks().forEach(t => t.stop());
  camStream = null; state.camOn = false;
  signSock.close();
  video.srcObject = null;
  drawOverlay(null);
  $("cam-placeholder").classList.remove("hidden");
  $("btn-cam").textContent = "Start camera"; $("btn-cam").classList.remove("stop");
  setBadge("idle", "Camera is off");
}

// ------------------------------------------------------------------ speaking the signer's words
function speakSigner(text) {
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
function setCaption(text, kind) {
  const c = $("caption");
  c.innerHTML = "";
  const s = document.createElement("span");
  s.className = kind + (kind === "final" ? " fade" : ""); s.textContent = text;
  c.appendChild(s);
}
function onSpeechMessage(m) {
  if (m.type === "speech_start") {
    setCaption("…", "partial");
  } else if (m.type === "partial") {
    if (!finished.has(m.id)) setCaption(m.text, "partial");
  } else if (m.type === "final") {
    finished.add(m.id);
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
  $("btn-mic").textContent = "Stop mic"; $("btn-mic").classList.add("stop");
}

function stopMic() {
  if (micStream) micStream.getTracks().forEach(t => t.stop());
  if (audioCtx) audioCtx.close();
  micStream = null; audioCtx = null; state.micOn = false;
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
  const o = signOverrides();
  if (Object.keys(o).length) signSock.send(JSON.stringify({ type: "config", sign: o }));
}
function applyLook() {
  document.body.classList.toggle("light", localStorage.getItem("theme") === "light");
  const size = localStorage.getItem("captionSize");
  if (size) document.documentElement.style.setProperty("--caption-size", size + "px");
}
function setupSettings() {
  applyLook();
  if (!state.features.settings_panel) return;
  const btn = $("btn-settings"), panel = $("settings");
  btn.classList.remove("hidden");
  btn.onclick = () => { panel.classList.toggle("hidden"); if (!panel.classList.contains("hidden")) build(); };
  function row(label, el) { const l = document.createElement("label"); l.textContent = label; panel.append(l, el); return el; }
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
    const reset = document.createElement("button");
    reset.className = "btn small ghost"; reset.textContent = "Reset to defaults"; reset.style.marginTop = "12px";
    reset.onclick = () => { ["voice", "rate", "captionSize", "theme", "signCfg"].forEach(k => localStorage.removeItem(k));
      Speech.voiceName = ""; Speech.rate = 0.95; applyLook(); document.documentElement.style.removeProperty("--caption-size");
      signSock.send(JSON.stringify({ type: "config", sign: state.signCfg })); build(); };
    panel.appendChild(reset);
  }
}

// ------------------------------------------------------------------ start-up
$("btn-cam").onclick = () => state.camOn ? stopCamera() : startCamera();
$("btn-mic").onclick = () => state.micOn ? stopMic() : startMic();

async function init() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    state.features = cfg.features || {}; state.signCfg = cfg.sign || {};
  } catch (e) {
    showBanner("Cannot reach the server. Is scripts/run_demo.sh running?");
  }
  try {
    const h = await (await fetch("/api/health")).json();
    if (h.stt_error) showBanner("Speech recognition unavailable: " + h.stt_error);
    $("model-info").textContent = `Model ep.${h.model_epoch} · ${(h.stt || "no STT").replace("faster-whisper", "Whisper")}`;
    $("model-info").title = `Sign model: ${h.model} (epoch ${h.model_epoch}) · Speech: ${h.stt} · VAD: ${h.vad} · all offline`;
  } catch (e) {}
  setupQuick();
  setupSettings();
  setupDownload();
  document.dispatchEvent(new CustomEvent("demo-ready"));
  // hands-free: start both right away (the browser asks for permission the first time)
  startCamera();
  startMic();
}
window.addEventListener("error", e => { console.error(e); });
init();
