// Backup page: pick a test-set clip, play it, recognise it on the server, speak the result.
"use strict";
let current = null, lastText = "";
window.clipResults = [];             // read by the end-to-end tests

async function loadList() {
  let clips;
  try {
    const r = await fetch("/api/clips");
    if (!r.ok) throw new Error(r.status);
    clips = await r.json();
  } catch (e) {
    showBanner("Cannot load the clip list – is the server running?");
    return;
  }
  const list = $("clip-list");
  list.innerHTML = "";
  clips.forEach(c => {
    const b = document.createElement("button");
    b.className = "clip-item";
    b.dataset.uid = c.uid;
    b.innerHTML = (c.best ? '<span class="star">★</span> ' : "") + "<b></b> <span class='stats'></span>";
    b.querySelector("b").textContent = c.text;
    b.querySelector(".stats").textContent = c.uid;
    b.onclick = () => select(c, b);
    list.appendChild(b);
  });
}

function select(c, btn) {
  current = c;
  document.querySelectorAll(".clip-item").forEach(x => x.classList.remove("active"));
  btn.classList.add("active");
  $("r-true").textContent = c.text;
  $("r-pred").textContent = "–"; $("r-pred").className = "";
  $("r-meta").textContent = "–";
  $("btn-run").disabled = false; $("btn-speak").disabled = true;
  $("clip-status").textContent = "loading video…";
  const v = $("clip-video");
  v.src = `/api/clip/${encodeURIComponent(c.uid)}.webm`;
  v.oncanplay = () => { $("clip-status").textContent = ""; };
  v.onerror = () => { $("clip-status").textContent = "video could not be played (recognition still works)"; };
  v.play().catch(() => {});
  recognise();                       // start right away; the result appears when ready
}

async function recognise() {
  if (!current) return;
  const uid = current.uid;
  $("btn-run").disabled = true;
  $("clip-status").textContent = "recognising (MediaPipe + model)…";
  try {
    const r = await fetch(`/api/recognize_clip/${encodeURIComponent(uid)}`, { method: "POST" });
    const res = await r.json();
    if (!r.ok || res.error) throw new Error(res.error || r.status);
    if (!current || current.uid !== uid) return;      // the user picked another clip meanwhile
    window.clipResults.push({ uid, ...res });
    lastText = res.text;
    $("r-pred").textContent = res.text || "(nothing recognised – please try another clip)";
    $("r-pred").className = res.text === res.reference ? "ok" : "bad";
    $("r-meta").textContent = `CER ${res.cer} · confidence ${Math.round(res.confidence * 100)}% · ` +
      `${res.frames} frames · MediaPipe ${res.mediapipe_s}s · model ${res.ms} ms`;
    $("clip-status").textContent = "";
    $("btn-speak").disabled = !res.text;
    if (res.text) Speech.speak(res.text);
  } catch (e) {
    $("clip-status").textContent = "";
    showBanner("Recognition failed: " + e.message + " – try another clip.");
  } finally {
    $("btn-run").disabled = false;
  }
}

$("btn-run").onclick = recognise;
$("btn-speak").onclick = () => lastText && Speech.speak(lastText);
loadList();
