# Overnight progress (2026-12-16 → 17)

Status: todo / doing / done / failed

| Step | Status | Notes |
|---|---|---|
| 0 Resume laptop MLP-BiLSTM training (bg, 2 threads, 2.5 h) | doing | started 22:20, logs/overnight_train.log |
| A1 src/infer.py + 10 test videos | done | epoch-32: 10 random test videos, beam CER 0.0636, greedy 0.0909 (results/demo_infer/epoch32) |
| A2 Sign capture WebSocket + state machine | done | app/server.py /ws/sign, app/sign_session.py |
| A3 Speech → text (VAD + whisper) | done | webrtcvad + faster-whisper base int8 |
| A4 Main screen | done | app/static/index.html |
| A5 /clips backup page | done | clips re-encoded to WebM (Chrome cannot play the MPEG-4 Part 2 mp4s) |
| A6 Robustness + scripts/run_demo.sh | done | |
| A7 E2E tests (Playwright) | done | 6/6 pass, also with no network (scripts/test_offline.sh) |
| tag demo-ready-core | done | |
| B1 letter reveal | done | flag features.letter_reveal |
| B2 name correction | done | data/names.txt (hand-written, not from ISL-FS) |
| B3 quick phrases | done | flag |
| B4 tracking quality meter | done | hand share of last 30 frames + frame brightness |
| B5 transcript download | done | |
| B6 settings panel | done | thresholds sent per connection, clamped server-side |
| B7 polished UI | done | fits 1280x720 + 1366x768, light/dark |
| 0b Evaluate final checkpoint, swap demo model | todo | waits for training end (~00:50) |
| extra: backup buttons, no-hands guard, watchdog, audio unlock, soak test, live-rate sim | done | see OVERNIGHT_LOG.md |
| C regression + tag demo-ready | todo | |
| C DEMO.md / PITCH.md / MORNING.md | todo | |
| C server left running | todo | |
