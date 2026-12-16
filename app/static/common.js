// Shared helpers for both pages: reconnecting WebSocket, speech output, small utils.
"use strict";

function $(id) { return document.getElementById(id); }

function nowTime() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function showBanner(text, kind) {
  const b = $("banner");
  if (!b) return;
  if (!text) { b.classList.add("hidden"); return; }
  b.textContent = text;
  b.className = "banner" + (kind === "info" ? " info" : "");
}

// WebSocket that reconnects by itself (1 s, 2 s, 4 s ... up to 10 s).
class ReconnectingSocket {
  constructor(path, { onMessage, onStatus, binaryType = "arraybuffer" } = {}) {
    this.path = path; this.onMessage = onMessage; this.onStatus = onStatus;
    this.binaryType = binaryType; this.ws = null; this.wanted = false; this.delay = 1000; this.timer = null;
  }
  get url() { return (location.protocol === "https:" ? "wss://" : "ws://") + location.host + this.path; }
  open() {
    this.wanted = true;
    if (this.ws && (this.ws.readyState === 0 || this.ws.readyState === 1)) return;
    const ws = new WebSocket(this.url);
    ws.binaryType = this.binaryType;
    ws.onopen = () => { this.delay = 1000; this.onStatus && this.onStatus(true); };
    ws.onmessage = (e) => {
      let msg; try { msg = JSON.parse(e.data); } catch { return; }
      this.onMessage && this.onMessage(msg);
    };
    ws.onclose = () => {
      this.onStatus && this.onStatus(false);
      if (this.wanted) {
        clearTimeout(this.timer);
        this.timer = setTimeout(() => this.open(), this.delay);
        this.delay = Math.min(this.delay * 2, 10000);
      }
    };
    ws.onerror = () => {};             // onclose follows and handles it
    this.ws = ws;
  }
  close() { this.wanted = false; clearTimeout(this.timer); if (this.ws) this.ws.close(); }
  get ready() { return this.ws && this.ws.readyState === 1; }
  send(data) { if (this.ready) { this.ws.send(data); return true; } return false; }
  get buffered() { return this.ws ? this.ws.bufferedAmount : 0; }
}

// ---- speech output: browser speechSynthesis (en-IN voice if present), backend pyttsx3 as fallback
const Speech = {
  voiceName: localStorage.getItem("voice") || "",
  rate: parseFloat(localStorage.getItem("rate") || "0.95"),
  voices: [],
  loadVoices() {
    if (!("speechSynthesis" in window)) return [];
    this.voices = speechSynthesis.getVoices();
    return this.voices;
  },
  pickVoice() {
    const v = this.loadVoices();
    return v.find(x => x.name === this.voiceName) || v.find(x => x.lang === "en-IN") ||
           v.find(x => (x.lang || "").startsWith("en")) || v[0] || null;
  },
  // speak(text, onStart, onEnd): onEnd is always called (also on errors)
  speak(text, onStart, onEnd) {
    let ended = false;
    const done = () => { if (!ended) { ended = true; onEnd && onEnd(); } };
    const fallback = () => {
      fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" },
                          body: JSON.stringify({ text, rate: Math.round(this.rate * 160) }) })
        .then(r => { if (!r.ok) throw new Error("tts " + r.status); return r.blob(); })
        .then(b => { const a = new Audio(URL.createObjectURL(b)); a.onended = done; a.onerror = done;
                     onStart && onStart(); return a.play(); })
        .catch(done);
    };
    const voice = this.pickVoice();
    if (!("speechSynthesis" in window) || !voice) { fallback(); return; }
    try {
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.voice = voice; u.lang = voice.lang; u.rate = this.rate;
      u.onstart = () => onStart && onStart();
      u.onend = done;
      u.onerror = (e) => {
        // "not-allowed": Chrome refused (no click on the page yet) -> try the server voice
        if (e && e.error === "not-allowed" && !ended) fallback(); else done();
      };
      speechSynthesis.speak(u);
      // safety net: never stay muted for long if the end event never comes
      setTimeout(done, 1500 + text.length * 180);
    } catch (e) { fallback(); }
  },
};
if ("speechSynthesis" in window) speechSynthesis.onvoiceschanged = () => Speech.loadVoices();

// Chrome only allows speech/audio output after the user has clicked or typed on the page once.
// The first click anywhere "unlocks" it (an empty utterance + a silent sound).
Speech.unlocked = false;
Speech.unlock = function () {
  if (Speech.unlocked) return;
  Speech.unlocked = true;
  try { if ("speechSynthesis" in window) speechSynthesis.speak(new SpeechSynthesisUtterance(" ")); } catch (e) {}
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const b = ctx.createBuffer(1, 1, 22050), src = ctx.createBufferSource();
    src.buffer = b; src.connect(ctx.destination); src.start(0);
    setTimeout(() => ctx.close(), 500);
  } catch (e) {}
  const hint = document.getElementById("audio-hint");
  if (hint) hint.remove();
  (Speech.onUnlock || []).forEach(f => { try { f(); } catch (e) {} });
};
Speech.onUnlock = [];
["pointerdown", "keydown", "touchstart"].forEach(ev => window.addEventListener(ev, Speech.unlock, { capture: true }));
