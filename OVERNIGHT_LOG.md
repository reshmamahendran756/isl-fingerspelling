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
