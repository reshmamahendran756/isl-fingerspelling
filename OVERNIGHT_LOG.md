# Overnight log 2026-12-17 → 18 (newest night first)

- 22:36 Start. `git tag night-start` (63fbac7). iSign keypoint extraction (pid 8422, 6 workers)
  at 2621/5175 after 1 h 35 min → expected end ~00:15. Demo server (watchdog) running on :8000.
  Phase A = low-CPU coding only, tests with ≤ 2 threads.
- 22:55 A1 LM: `src/utils/char_lm.py` (5-gram, interpolated Witten-Bell, pure Python),
  shallow fusion in `beam_search_nbest` (lm, alpha, beta; no LM = identical old search),
  `tools/build_char_lm.py`. Sources: ISL-FS standard TRAIN texts (895 distinct), iSign labels (3,991 distinct),
  Wikidata (CC0) given (3,615) + family (3,340) names of Indian citizens, GeoNames IN (CC BY 4.0) places (6,620)
  ≥ 5,000 people + states/districts, data/names.txt. Variants islfs / islfs_isign / all.
  Val perplexity 10.8 / 8.66 / 8.44. Honesty note: val texts found verbatim in iSign labels
  16/101, in ISL-FS train 20/101 (results/lm/corpus_stats.json). Decision: tune variant +
  alpha + beta on ISL-FS VAL with epoch 84 now (2 workers, ~40 min), grid alpha
  {0.1..1.0} x beta {0..3}. First check: beam 0.0405 → 0.0351 (all, a 0.3, b 1).
  Caveat: val = 101 clips / ~1,390 letters, so 0.001 CER ≈ 1.4 letters: small differences are noise.
- 22:50 A3 + A5 done: webcam asks 1280x720@30 (ideal; fallbacks 640x480, any), real size
  sent to the server log + /api/health. Model choices in demo.yaml (`model.choices`, base +
  isign), all installed ones loaded at start, switch = global (simplest for a one-laptop demo;
  resets on restart). LM/TTA per model, OFF until validation says otherwise. Firefox note by
  user-agent check (not browser-tested: no Firefox in Playwright here). New e2e test passes.
- 23:00 A2 framing code: crop rule from ISL-FS train framing (tools/eval_framing.py --measure:
  shoulder width 0.526 of width, midpoint 0.504/0.46, H/W 1.18). One box per clip from Pose
  on 5 frames; crop only if zoom ≥ 1.25 (so ISL-FS-like clips are never touched). Config
  `sign.framing: false` until the validation run (canvas 1280x720, scales 1.0/0.5/0.3, with
  and without crop) — waiting for the LM grid to finish (≤ 2 extra processes in phase A).
  Smoke test (2 clips): runs, zoom 2.2 at scale 1.0, 4.3 at 0.5.
- 23:15 C prep: train.init_checkpoint, deadline-aware epochs, --finish-at-deadline,
  --bench-batches; configs/finetune_isign.yaml (base = baseline_mlp_laptop, iSign w 0.5,
  frame loss 0.3, lr 2e-4 — the base run ended at 6.25e-05 so 2e-4 is "lower than scratch
  1e-3 but can still move", patience 6, lr_patience 2). B2 filter in the dataset
  (data.isign_max_missing_pct). Dry run on the clips extracted so far (allow_missing): 6,795
  segments with keypoints, filter 40 % drops 184; epoch-84 weights load (only frame_out new);
  1 thread under full load: 3.0 s/batch, 239 batches → ~12 min/epoch.
- 23:16 A1 LM grid done (epoch 84, ISL-FS VAL, 101 clips): beam 0.0405 (69 exact) → best
  0.0315 (77 exact) with LM "all" (a 0.5 b 2 / a 0.7 b 2 / a 0.7 b 3 tie; islfs_isign a 0.7
  b 3 also 0.0315). The region a 0.5–0.7, b 1–3 of "all" is 0.0315–0.0342 everywhere →
  robust, not a lucky point. ISL-FS-train-only LM is worse (best 0.036): the names lists
  help. DECISION: LM "all", alpha 0.7, beta 2.0 (tie broken by the steadier grid
  neighbourhood). Decode time with LM ~0.36 s/clip (beam alone ~0.33 s). File:
  results/lm/decoding_epoch84_val.json.
- 23:25 A4 TTA (epoch 84, VAL): no TTA greedy 0.0396 / beam 0.0405 / LM(0.7,2) 0.0315;
  TTA log-prob mean 0.0432 / 0.0396 / 0.0351; TTA prob mean 0.0405 / 0.0378 / 0.0387.
  Model time 30 → 80 ms per clip (far below the 6 s limit). DECISION: TTA OFF (with the LM,
  which is the setup that matters, it is worse). Base model default = LM on (a 0.7, b 2).
  Check: e2e uploads (3 test clips) + vocabulary + model dropdown pass with the LM on.
  Started tools/eval_framing.py (2 workers, scales 1.0 / 0.5 / 0.3).
- 00:13 B0 extraction finished (all 5,175 queued clips); its final handedness check crashed
  on the 19 zero-byte files from the power cut.
- 00:14 B1: deleted the 19 zero-byte .npz (list: logs/isign_zero_byte_files.txt), re-ran the
  extraction: 19/19 done in 44 s, 0 failures. FINAL: 7,682 iSign clip files, 0 empty; all
  9,156 usable segments (7,680 clips) have keypoints. Handedness check 99.3 %.
- 00:15 B2 quality (tools/isign_keypoint_quality.py → results/isign_fs/keypoint_quality.md):
  frames with a hand missing: iSign 300 px 7.65 %, iSign large 8.81 %, ISL-FS 6.28 %.
  Threshold 40 % keeps 97.3 % of iSign segments while 99.5 % of ISL-FS videos would pass, so
  it only removes outliers worse than nearly all ISL-FS. DECISION: 40 % (as suggested; 30 %
  would also drop ISL-FS-quality clips: 98.3 % pass). On the 9,156 training segments: 252
  dropped, 8,904 kept.
- 00:21 C thread benchmark (20 batches each, framing eval running in parallel): 2 threads
  1.14 s/batch (5.9 min/epoch), 4 threads 1.52, 6 threads 1.58 → 2 threads (hybrid CPU,
  same as the earlier profile). Train = 994 ISL-FS + 8,904 iSign = 9,898.
- 00:23 C fine-tune started: scripts/overnight_finetune.sh (deadline 05:30, --resume up to
  3 attempts, --finish-at-deadline). Epoch 0 (= epoch 84 model) val CER 0.0396 ✓.
- 00:42 C: epochs 1-3 val CER 0.0567 / 0.0477 / 0.0558 (start 0.0396): fine-tuning first
  gets worse (new data + random frame head). With min_epochs 0 / patience 6 it would have
  stopped at epoch 6 before it can recover. DECISION: min_epochs 12, patience 8 (schedule
  only, still selected on VAL CER); killed after epoch 3 was saved and resumed (attempt 2).
  Epoch time 4.6-6.3 min.
- 00:50 A2 framing validation done (73 min, results/framing/val_framing.md; beam, no LM):
  scale 1.0 no crop 0.0414 / crop 0.0423; 0.5: 0.0405 / 0.0369; 0.3: 0.0432 / 0.0396. Hands
  found in 99.9 % of frames in every condition (MediaPipe is robust; the crop helps tracking
  quality, not detection). Crop hurt a little at desk distance (zoom ~2.1) → threshold sweep on
  the per-clip results (VAL): min_zoom 2.55–3.58 keeps desk distance unchanged (0 clips
  cropped) and keeps both far-away gains; originals untouched (only 1/101 had zoom ≥ 1.25,
  at 1.26). DECISION: framing ON, min_zoom 3.0. Caveat: far-away signer is simulated
  (shrunk clips on grey), gains are ~5 letters of ~1,390. New e2e test: far clip (scale 0.35)
  is cropped and still "raebareli"; the normal clip is not cropped. Cost ~0.6 s per clip warm
  (one Pose model reused, grab() sampling).
- 00:51 C: epochs 4-5 val CER 0.0522 / 0.0504 (start 0.0396).
- 01:01 C bug found + fixed: the LR scheduler only stepped from min_epochs on (meant for the
  all-blank phase of a fresh model), so raising min_epochs to 12 had also frozen the LR at
  2e-4; val CER sat at 0.050–0.054 for epochs 4–7. New `train.lr_schedule_start` (default =
  min_epochs, old configs unchanged), 0 for the fine-tune. Resumed after epoch 7 (attempt 3 of
  the wrapper = its last automatic retry; I watch it and resume by hand if needed).
- 01:30 Checks with the current defaults (LM on, framing on) on a test server (:8766): all
  16 tests of tests/test_demo_e2e.py pass (live full-rate + low-fps, speech, clips, uploads,
  errors, vocabulary, model dropdown, far signer) and all 5 of tests/test_demo_e2e_ui.py (two
  panels, recording status, alphabet, browser overlay + fallback). Fine-tune epochs 8-11 val
  CER 0.0495 / 0.0432 / 0.0450 / 0.0441 (start 0.0396).
- 01:41 C stopped by itself after epoch 12 (my bug): "bad epochs" were counted from the best
  epoch (= epoch 0, the start), so at min_epochs 12 the count was already 12 > patience 8 →
  early stop + test of best.pt (= still the epoch-0 weights; the fine-tune had not beaten
  0.0396 greedy yet: epochs 9-12 0.0432 / 0.0450 / 0.0441 / 0.0423, still improving). The
  written test CER is of the unchanged epoch-84 weights; NOT read, NOT used (file renamed to
  metrics_stopped_epoch12_by_patience_bug.json, local only). FIX: train.patience_after_min_epochs
  (fine-tune only; baseline configs unchanged): only epochs after min_epochs count. Resumed
  from last.pt (epoch 12) with a fresh wrapper at 01:43. ~10 min lost.
- 01:45 DECISION: phase D compares the best FINE-TUNED epoch (≥ 1, lowest val greedy CER, same
  criterion as best.pt) — `best_finetuned.pt`, kept by tools/snapshot_best_finetuned.py (watcher,
  copies last.pt after each new best epoch). Reason: if the fine-tune never beats its start,
  best.pt stays the epoch-84 weights and an "ISL-FS + iSign" model made from it would be the old
  model under a new name. Epoch 12 (val 0.0423) snapshotted by hand before epoch 13 began.
- 02:15 C epochs 13-19 val CER 0.0405 / 0.0450 / 0.0441 / 0.0423 (lr → 1e-4) / 0.0405 / 0.0423 /
  0.0387 → first epoch better than the start (0.0396): best.pt + best_finetuned.pt = epoch 19.
  Probe (epoch 12, VAL, not used for any choice yet): beam 0.0378, beam+LM 0.0297 — the
  fine-tune helps the beam search more than greedy.
- 03:15 C epochs 20-32: best 0.0369 (ep 22) → 0.0360 (ep 26) → 0.0351 (ep 30); lr 1e-4 → 5e-5
  → 2.5e-5 by the plateau scheduler. Early stop expected at epoch 38 (~03:50) unless it improves.
- 03:38 C finished: early stop after epoch 38 (8 epochs without a better val CER after epoch
  30). Best epoch 30: val greedy CER 0.0351 (start 0.0396). best.pt = best_finetuned.pt =
  epoch 30. 38 epochs × ~4.5 min; done 1 h 50 min before the 05:30 budget. Phase D starts now.
- 03:40 D VALIDATION comparison (results/overnight/val_comparison.md; same LM grid α 0.3–1.0
  × β 1–3 for every model/TTA; ties → steadiest neighbourhood): epoch84 beam 0.0405 / +LM
  0.0315; fine-tune (epoch 30) beam 0.0342 / +LM 0.0270 (78/101 exact); TTA worse in every
  case with the LM. DECISION: default = fine-tune + LM α 0.3 β 2.0, no TTA (α 0.3 is the grid
  edge, but α 0.5 gives 0.0297 and all α ≤ 0.5 with β ≥ 2 beat no-LM; no extra search on
  101 clips). Installed: models/demo_model_isign.pt (= best_finetuned.pt = best.pt, epoch 30),
  demo_config_isign.yaml, source note; demo.yaml default isign; base keeps α 0.7 β 2.
- 03:42 D TEST (once, settings fixed before): old default greedy 0.0332 / beam 0.0332
  (146/202 exact) → new default greedy 0.0252 / beam+LM 0.0204 (162/202). Info-only rows
  after the choice: epoch84+LM 0.0306, fine-tune without LM 0.0252 (both parts help).
- 03:45 Demo server restarted with `bash scripts/run_demo.sh` (http://localhost:8000): both models
  loaded, default isign (LM α 0.3 β 2), base (LM α 0.7 β 2). Fix: /api/health model_source showed
  the epoch-84 note for every model → now the active model's note.
- 03:52 Full e2e on :8000 with the new default: test_demo_e2e.py 16/16 + test_demo_e2e_ui.py 5/5
  (230 s), offline (scripts/test_offline.sh) 16/16. Uploads raebareli / antigua / pragyan exact,
  vocabulary rwanda, far signer cropped + exact. Live low-fps fallback words still vary per run
  (e.g. "aebareli", "praguan"): those use the few live frames; full-rate results were exact.
- 03:58 E MORNING.md written (replaces the 2026-12-16 one; old text in git history 94420c9).
  Unit tests 101 pass, safety check clean. Tag night-done on this commit. Server left running.

---

# Overnight log

Decisions and problems, in time order.

- 22:17 Start. Epoch-32 checkpoint (val CER 0.0692 greedy) copied to `models/epoch32_best.pt`
  (+ last.pt, config) BEFORE resuming, because the resumed run overwrites best.pt.
- 22:20 Training resumed: `src.train --config configs/baseline_mlp_laptop.yaml --split standard
  --resume --threads 2 --deadline now+2.5h` → logs/overnight_train.log. Early stopping on val CER
  (patience 20) is the existing logic in src/train.py. If the deadline hits first, the run stops
  without testing; then I test best.pt myself.
- Training videos are 29.97 fps (199/200 checked), so "resample to 30 fps" matches training.
- Found: openai-whisper, mediapipe 0.10.21, uvicorn, Playwright's Chromium + ffmpeg already in
  ~/.cache/ms-playwright. No system ffmpeg / espeak. spd-say exists.
- 22:35 A1 done. `python -m src.infer --n 10` on 10 random standard-test videos (MediaPipe run on
  the mp4): beam CER 0.0636, greedy CER 0.0909, 3/10 exact (results/demo_infer/epoch32/).
  Confidence = mean peak probability of the emitted letters (greedy path).
- Whisper speed (while training runs on 2 threads): faster-whisper int8, 4 threads, 1.9 s English
  sentence: base 3.3 s (1.7x real time), small 12.5 s (6.5x). small is over the 2x limit → base.
  Random-noise input is much slower (temperature fallback), so the VAD gate matters.
- pyttsx3 works (espeak library present even without the espeak binary): used to make the test WAV.
- 22:30 Server (FastAPI) + page running. Only the latest webcam frame is processed (older ones
  dropped); MediaPipe runs in its own worker thread per connection with the training settings.
- Fix: the "still hands" stop rule fired when the hands vanished (the window still held a few
  frames with hands) and added a trailing letter ("raebarelik"). Now: still-stop needs hands in
  ≥90% of the window, and every recording is cut after the last frame with a raised hand.
- Finding: the ISL-FS mp4s are MPEG-4 Part 2 ("FMP4"), which Chrome cannot play → /clips serves
  VP8 WebM copies made with OpenCV (data/cache/clips_webm, not committed).
- Speech test first failed: the sign side spoke a result during the sentence, and the mic mute
  (by design: no self-transcription) threw the phrase away. The speech test now uses an empty
  camera feed. Language from a partial is reused for the final (saves one Whisper pass).
- Chromium headless has no speechSynthesis voices → the pyttsx3 backend fallback (/api/tts) was
  used in the tests (cache in data/cache/tts). Real Chrome on the desktop uses its own voices.
- 22:37 A7: tests/test_demo_e2e.py 6/6 pass (3 live sign clips, speech captions, /clips, no
  external URLs). Also 6/6 inside `unshare -rn` (no network at all): scripts/test_offline.sh.
  Live-pipeline results (epoch 32): raebareli → raebareli, antigua → antigua, pragyan → pragan.
  Results vary a little run to run (frame timing). results/demo_tests/e2e_results.json.
- Screenshots show the interpreters' faces → kept local (gitignored), like the face crops.
- 22:45 Added backup controls for the demo: "● Record sign" (manual start/stop of a recording) and
  "🎤 Hold to talk" (push-to-talk, bypasses the VAD). E2E test added for both.
- Bug found by that test: Record with nobody in view gave the word "a" (the model outputs
  something even for empty input). Guard: a recording needs a hand in ≥30% of its frames
  (sign.min_hand_frac), else "No hands seen – please sign again slowly". 7/7 E2E pass.
- Live results differ a little between runs (e.g. antigua → "anitigua" once): frame timing /
  dropped frames change MediaPipe tracking. Noted for MORNING.md.
- 22:55 B2: data/names.txt (225 common Indian names/surnames/cities/states + a few counter words),
  written by hand, NOT taken from the ISL-FS transcripts (that would leak test labels into the
  demo). Suggestion only within 1-3 letters (by word length); the user must tap "Yes".
- 22:47 B3 quick phrases, B4 quality meter (warning after 3 s if the frame is dark or the body is seen but hands are rarely tracked), B5 .txt download. 18/18 tests pass (E2E + unit).
- 22:49 B6 settings panel (voice, rate, caption size, theme, 4 detection sliders; saved in localStorage; server clamps values to safe ranges and keeps them per connection). 18/18 pass.
- 22:53 B7 polish (model info chip, caption fade, small-screen rules). Light-meter now uses the centre of the frame (black letterbox bars fooled it). Seen: while Whisper + training run, MediaPipe drops to 7-9 fps and live accuracy drops (antigua → antigu); to re-check after training ends.
- 22:55 run_demo.sh now starts a watchdog loop (setsid + nohup): if the server dies it restarts after 3 s. Tested with kill -9: back in ~5 s. 'run_demo.sh stop' stops loop + server.
- 23:01 Real-Chrome risk fixed: Chrome blocks speechSynthesis/audio (and may suspend the mic AudioContext) until the first click on the page. Added a 'click anywhere once' hint; the first click unlocks speech + resumes the mic; if the browser voice is refused ('not-allowed') the server voice is used. E2E tests no longer use --autoplay-policy override: they click once like a user. 18/18 pass.
- 23:01 Hindi check: only a synthetic espeak Hindi voice is available offline. Whisper base detected it as English (p=0.23) and even forced-Hindi output was wrong ('आपकादाम प्यावे' for 'नमस्ते, आपका नाम क्या है?'). The Hindi path is wired up (auto-detect limited to en/hi) but NOT verified with real speech. Tip: speech.languages: [hi] forces Hindi.
- 23:06 tools/live_sim.py (20 test clips, MediaPipe on the frames a processor at N fps would see, epoch 32): beam CER 0.096 @30 fps, 0.110 @20, 0.123 @10 (exact 7/7/6 of 20). results/demo_live_sim/epoch32/. → Whisper partial captions now pause while a sign recording is in progress (finals still run), to keep MediaPipe fast.
- 23:08 Side effect found + fixed: 'pip install fastapi' had upgraded starlette to 1.10, but requirements.txt pins starlette<1.0 (Starlette 1.x breaks the Streamlit labelling tool). Now fastapi 0.163.2 + starlette 0.52.1 (pip check clean). Full test suite: 79 passed (61 old + 9 demo unit + 9 demo e2e).
- 23:19 Soak test (tools/soak_test.py, 10 min, fake camera loops the raebareli clip, fake mic loops the sentence NON-STOP, training running): 0 page errors, server memory flat (~1.27 GB; no leak), 97 sign results + 42+ captions. But only 17/97 sign results were exactly 'raebareli' (others: raebrli 6, raebare 5, raebreli 4 ...): under heavy CPU load live accuracy drops a lot. results/demo_tests/soak.json. In the real demo speech and signing rarely overlap, and training will be stopped.
- 00:08 Training ended by early stopping at epoch 104 (best epoch 84, val CER 0.0396). Final model on the standard test split (202): greedy CER 0.0332, beam CER 0.0332 (epoch 32: 0.0651 / 0.0629). Copied to models/demo_model.pt; server restarted. 10 test videos via MediaPipe: beam CER 0.0364, 7/10 exact. 5 best clips verified through /api/recognize_clip and pre-computed at server start (own thread, so user clicks never wait behind it). 79/79 tests pass.
- 00:13 Whisper re-check with the CPU free: small 0.35x real time alone (base 0.15x), so small passes the 2x rule. Tried it in the app: all tests pass, but the caption latency in the E2E speech test was 14.8 s (base: 1.9-3.1 s), since partials + language detection + final queue up. Reverted to base for the demo (reliability first). To try small: speech.whisper_model: small. Live-rate sim with the final model (20 clips): beam CER 0.079 @30 fps, 0.083 @20, 0.096 @10 (exact 9/8/6).
- 00:19 Soak 2 (final model, training stopped, silent mic, 5 min, clip raebareli looping): 48/48 results exactly 'raebareli', 0 page errors, memory flat. Compare soak 1 (epoch 32, training + non-stop speech): 17/97. → free CPU matters a lot for the live demo. PITCH.md tables filled from result files.
- 00:23 Part C: regression 79/79 (unit + e2e), offline e2e 8/8. MORNING.md written. All features were finished before the 05:00 freeze, so the freeze/tag happened early. Server left running with the watchdog. models/*.yaml + source note committed; weights and models/whisper/ stay local.
