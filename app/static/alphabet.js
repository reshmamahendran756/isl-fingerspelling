// Alphabet page: one ISL-FS example of every letter, drawn as a looping hand + arm skeleton.
// Data: /api/alphabet (official letter annotations + our MediaPipe keypoints; no images, no faces).
"use strict";

const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                    [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const ARM_EDGES = [[0,1],[0,2],[2,4],[1,3],[3,5]];        // shoulders, elbows, wrists
const COL = { l: "#f3a73b", r: "#b48cff", arm: "#8a93a8" };
const GRID_SPEED = 0.4;                                   // grid plays at 0.4x real speed
const HOLD_S = 0.5;                                       // short pause on the last frame of a loop

window.alphabetState = { letters: [], spoken: [], drawn: 0, opened: null };
const anims = [];                                          // {canvas, ctx, item, t, speed}

// Fit all frames of one example into the canvas (same scale for the whole loop).
function frameBox(item) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const f of item.frames) for (const part of [f.l, f.r, f.arm]) if (part) for (const [x, y] of part) {
    const px = x * item.width, py = y * item.height;
    x0 = Math.min(x0, px); y0 = Math.min(y0, py); x1 = Math.max(x1, px); y1 = Math.max(y1, py);
  }
  return { x0, y0, x1, y1 };
}

function draw(a) {
  const { canvas, ctx, item, box } = a;
  const W = canvas.width, H = canvas.height, n = item.frames.length;
  ctx.clearRect(0, 0, W, H);
  const cycle = n + HOLD_S * item.fps;                    // frames per loop (incl. the pause)
  const i = Math.min(n - 1, Math.floor(a.t % cycle));
  const f = item.frames[i];
  const pad = 0.08, bw = box.x1 - box.x0, bh = box.y1 - box.y0;
  const s = Math.min(W * (1 - 2 * pad) / bw, H * (1 - 2 * pad) / bh);
  const ox = (W - bw * s) / 2, oy = (H - bh * s) / 2;
  const P = ([x, y]) => [ox + (x * item.width - box.x0) * s, oy + (y * item.height - box.y0) * s];
  const lw = Math.max(1.5, W / 110);
  const lines = (pts, edges, colour, width) => {
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.lineCap = "round";
    for (const [p, q] of edges) { const A = P(pts[p]), B = P(pts[q]);
      ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke(); }
  };
  if (f.arm) lines(f.arm, ARM_EDGES, COL.arm, lw * 1.6);
  for (const k of ["l", "r"]) {
    if (!f[k]) continue;
    lines(f[k], HAND_EDGES, COL[k], lw);
    ctx.fillStyle = COL[k];
    for (const p of f[k]) { const [x, y] = P(p); ctx.beginPath(); ctx.arc(x, y, lw * 0.9, 0, 7); ctx.fill(); }
  }
  window.alphabetState.drawn++;
}

let last = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  for (const a of anims) { a.t += dt * a.item.fps * a.speed(); draw(a); }
  requestAnimationFrame(tick);
}

function addAnim(canvas, item, speed) {
  const a = { canvas, ctx: canvas.getContext("2d"), item, t: 0, speed, box: frameBox(item) };
  anims.push(a);
  return a;
}

function say(letter) {
  window.alphabetState.spoken.push(letter);
  Speech.speak(letter.toUpperCase());
}

// ---- enlarged letter
let modalAnim = null;
function openLetter(item) {
  window.alphabetState.opened = item.letter;
  $("modal-title").textContent = `Letter ${item.letter.toUpperCase()}`;
  $("modal-info").textContent = `ISL-FS clip ${item.uid}, frames ${item.start_frame}–${item.end_frame - 1} ` +
    `(${item.n_frames} frames at ${item.fps.toFixed(2)} fps, ${item.train ? "train" : "not train"} split), ` +
    `both hands seen in ${Math.round(item.both_frac * 100)}% of frames; chosen from ${item.n_candidates} examples.`;
  if (modalAnim) anims.splice(anims.indexOf(modalAnim), 1);
  modalAnim = addAnim($("modal-canvas"), item, () => +$("speed").value);
  $("letter-modal").classList.remove("hidden");
  say(item.letter);
}
function closeLetter() {
  $("letter-modal").classList.add("hidden");
  if (modalAnim) { anims.splice(anims.indexOf(modalAnim), 1); modalAnim = null; }
  window.alphabetState.opened = null;
}
$("modal-close").onclick = closeLetter;
$("letter-modal").onclick = e => { if (e.target === $("letter-modal")) closeLetter(); };
document.addEventListener("keydown", e => { if (e.key === "Escape") closeLetter(); });
$("modal-say").onclick = () => window.alphabetState.opened && say(window.alphabetState.opened);
$("speed").oninput = () => { $("speed-value").textContent = (+$("speed").value).toFixed(2) + "×"; };

async function init() {
  let data;
  try {
    const r = await fetch("/api/alphabet");
    data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.status);
  } catch (e) {
    $("alphabet-grid").textContent = "";
    showBanner("Could not load the alphabet: " + e.message);
    return;
  }
  const grid = $("alphabet-grid");
  grid.textContent = "";
  for (const item of data.letters) {
    const card = document.createElement("button");
    card.className = "letter-card"; card.dataset.letter = item.letter;
    const h = document.createElement("div"); h.className = "letter-name"; h.textContent = item.letter.toUpperCase();
    card.appendChild(h);
    if (item.missing) {
      const m = document.createElement("div"); m.className = "stats"; m.textContent = "no example";
      card.appendChild(m); card.disabled = true;
    } else {
      const c = document.createElement("canvas"); c.width = 170; c.height = 150;
      card.appendChild(c);
      addAnim(c, item, () => GRID_SPEED);
      card.onclick = () => openLetter(item);
    }
    grid.appendChild(card);
  }
  window.alphabetState.letters = data.letters.map(x => x.letter);
  requestAnimationFrame(tick);
}
init();
