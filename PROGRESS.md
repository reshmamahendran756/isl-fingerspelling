# Overnight progress (2026-12-17 → 18) — reread this after losing context

Rules: work only in this repo; no sudo / system changes / git push; commit after every working
step; 3 failures → log, revert to last good commit, move on. Choose ONLY on ISL-FS VALIDATION
CER; test CER only in the final table. Log every decision in OVERNIGHT_LOG.md.
Safety tag: `night-start` (= 63fbac7). Goal: http://localhost:8000 with all features + best model.

Status: todo / doing / done / failed / skipped

| Step | Status | Notes |
|---|---|---|
| A1 char n-gram LM (ISL-FS train + iSign + names/places), shallow fusion alpha/beta | done | LM all a 0.7 b 2: val beam 0.0405 → 0.0315; default on for base |
| A2 signer framing crop (pose → upper-body crop, stable per clip), padded-canvas validation | done | ON, min_zoom 3 (val: far 0.0405→0.0369, 0.0432→0.0396; desk unchanged) |
| A3 webcam 1280x720@30 request + log real resolution | done | fake cam gives 640x480 (logged); fallbacks 640x480, any |
| A4 TTA speed 0.9/1.0/1.1 (keep only if val CER better and < 6 s) | done | epoch 84: off (worse with LM); re-checked for the fine-tuned model in D |
| A5 model dropdown + top-bar model name; Firefox note "Use Chrome…" | done | e2e test passes; Firefox note not browser-tested (no Firefox in Playwright) |
| B0 wait for iSign extraction (pid 8422; check every 10 min) | done | finished 00:13 |
| B1 delete 0-byte npz, re-extract missing, final count | done | 19 redone; 7,682 files, 9,156 segments all with keypoints |
| B2 quality filter (hands missing > 40 %?) | done | 40 %: 252 of 9,156 dropped |
| C fine-tune epoch-84 on ISL-FS + iSign (w 0.5, lambda 0.3), thread benchmark, ends ≤ 05:30 | done | best epoch 30, val greedy 0.0351 (start 0.0396); ended 03:38 |
| C' tune LM alpha/beta on val with epoch-84 | done | done early (A1) |
| D compare on VAL (model × LM × TTA), pick default, TEST table | done | fine-tune + LM: val 0.0270; TEST beam 0.0332 → 0.0204 |
| D install models/demo_model_isign.pt, restart server, full e2e, tag night-done | done | server :8000 restarted 03:45; e2e 16+5 and offline 16 pass |
| E MORNING.md | done | replaces the 2026-12-16 one (still in git history, 94420c9) |
