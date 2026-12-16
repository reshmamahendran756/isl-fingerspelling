# MORNING.md – read this first (overnight run 2026-12-16 22:17 → 2026-12-17 ~00:30)

## Is it running?
**Yes.** The demo server was left running in the background (with a watchdog that restarts it
after a crash):

- **Open in Chrome: http://localhost:8000** (backup page: http://localhost:8000/clips)
- **Click once anywhere on the page.** Chrome only allows voice output (and sometimes the
  microphone) after one click; a blue hint says so.
- Check: `curl -s localhost:8000/api/health` → `"ok": true, "model_epoch": 84`
- Restart: `bash scripts/run_demo.sh`   ·   Stop: `bash scripts/run_demo.sh stop`
- Log: `logs/demo_server.log`

## What works (all tested in a real Chromium with a fake webcam/mic, see below)
- **Signer → text → speech:** hands raised above the elbows for 5 frames → recording starts;
  hands down for 0.8 s / still for 1 s / 8 s max → stops → resampled to 30 fps → model + beam
  search → chat bubble (letters appear one by one, coloured by confidence) → spoken aloud.
  Same MediaPipe settings, 54 points and preprocessing as training (`src/infer.py` imports it).
- **Speaker → captions:** mic → webrtcvad → faster-whisper **base** int8 → grey partial
  captions, white final caption (40 px bar) + chat bubble. Mic is muted while the app speaks.
- **/clips** backup page: test-set video plays, is recognised through the same pipeline,
  true vs predicted shown + spoken. The 5 ★ clips are pre-computed at start (instant).
- Extras (all on, each with a flag in `configs/demo.yaml → features`): letter reveal, "Did
  you mean …?" (data/names.txt), quick phrases, tracking-quality meter + light warning,
  transcript .txt download, settings panel (voice, rate, caption size, theme, thresholds).
- Robustness: camera/mic permission messages, WebSocket auto-reconnect, "No hands seen /
  Please sign again slowly", server errors as a banner, **● Record sign** and **🎤 Hold to
  talk** backup buttons, server watchdog, works with **no network** (tested).

## The model: test CERs (standard split, 202 test clips, 1 seed, laptop CPU)
| Checkpoint | Greedy CER | Beam CER | Source |
|---|---|---|---|
| epoch 32 (start of the night) | 0.0651 | 0.0629 | `results/demo_model_eval/epoch32.json` |
| **epoch 84 (final; early stopping at epoch 104)** — now the demo model | **0.0332** | **0.0332** | `results/runs/baseline_mlp_laptop/standard/seed0/metrics.json` |

Training resumed at 22:20 and stopped by itself (early stopping, patience 20) at about 00:00.
This is a single-seed MLP-BiLSTM **demo** model; the paper still needs 3 seeds + signer folds.

## End-to-end test results (`python -m pytest tests/test_demo_e2e.py -v`, 8 tests)
| Test | Normal run 00:21 · offline run 00:24 (`results/demo_tests/e2e_results.json` = offline run) |
|---|---|
| Live sign, raebareli | ✓ "raebareli" · ✓ "raebareli" |
| Live sign, antigua | "antiggua" · "antiggua" (pipeline ✓, 1 extra letter) |
| Live sign, pragyan | ✓ "pragyan" · "pragan" (pipeline ✓) |
| Speech captions (TTS sentence) | ✓ "Hello, your token number is 25. Please wait at counter 3." (caption 1.9 s · 3.4 s after speech end) |
| /clips page | ✓ (video plays, recognised) |
| Record button + Hold-to-talk + empty result | ✓ ("No hands seen – please sign again slowly") |
| UI extras (name correction, quick phrases, light warning, download, settings) | ✓ |
| No external URLs in the app | ✓ |
All unit tests: `python -m pytest tests -q` → **79 passed**. Offline (no network at all):
`bash scripts/test_offline.sh` → **8 passed**. Screenshots: `results/demo_tests/*.png` (local only).
Soak test (5 min, clip looping as webcam, final model): **48/48** exactly right, memory flat.

## What failed or was changed / disabled
- **Whisper small** was tried (fast enough alone: 0.35× real time) but the caption delay in
  the app was 14.8 s → kept **base** (`speech.whisper_model`).
- **Hindi captions are not verified**: only a robotic espeak Hindi voice was available, and
  Whisper base did not recognise it. English works.
- **Live accuracy depends on free CPU:** with training + non-stop speech running, the same
  clip was right only 17/97 times; with the CPU free 48/48. Frame-rate simulation: beam
  CER 0.079 @30 fps → 0.096 @10 fps. Close other programs during the demo.
- Live results vary a little between runs (frame timing), e.g. antigua → "antiggua".
- Headless Chromium has no browser voices, so the tests used the server voice (pyttsx3);
  your real Chrome should use its own voices (en-IN if installed).
- Side effect fixed: installing FastAPI had upgraded starlette to 1.x (breaks the Streamlit
  labelling tool); now fastapi 0.163.2 + starlette 0.52.1 as `requirements.txt` wants.
- The ISL-FS mp4 files use a codec Chrome cannot play → /clips serves WebM copies
  (`data/cache/clips_webm/`, not committed).
- Nothing was tested with a **real webcam, a real microphone or a real person**: that is
  the first thing to do.

## The 3 things to check first
1. **Real webcam + yourself:** open http://localhost:8000, click once, raise both hands
   and fingerspell a short name slowly, then drop your hands. Does the badge go Recording →
   Recognising → ✓, and do you hear the name? (If it never starts: Settings ⚙ → lower
   "Frames with raised hand to start", or use ● Record sign.)
2. **Real microphone:** say a sentence. Grey caption while speaking, white one ~2-3 s after
   you stop? Does it caption the app's own voice? (It should not.) If the VAD misbehaves:
   🎤 Hold to talk.
3. **/clips page** in your Chrome: click a ★ clip → the video plays and the name is spoken.
   This is the fallback for the demo, so make sure it works on the presentation laptop.

## Where things are
- `OVERNIGHT_LOG.md` (every decision/problem, in time order), `PROGRESS.md` (checklist),
  `DEMO.md` (3-minute script, best clips, tuning, backup plan), `PITCH.md` (pitch + real numbers).
- Code: `app/` (server + pages), `src/infer.py`, `configs/demo.yaml`, `scripts/run_demo.sh`,
  `tests/test_demo_unit.py`, `tests/test_demo_e2e.py`, `tools/` (e2e media, eval, soak, live sim).
- Git tags: `demo-ready-core` (Part A), `demo-ready` (final). Nothing was pushed.
- Models (not in git): `models/demo_model.pt` (= `final_best.pt`), `epoch32_best.pt`,
  `models/whisper/` (base + small).
