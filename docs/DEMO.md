# DEMO.md – Two-way ISL Conversation (3-minute demo)

## Before the demo (5 minutes)
1. Start: `bash scripts/run_demo.sh` → open **http://localhost:8000** in **Chrome**.
   (Everything runs offline on the laptop CPU. Stop with `bash scripts/run_demo.sh stop`.)
2. Allow camera + microphone when Chrome asks (once).
3. Check the top bar: **● Sign** and **● Speech** must be green.
4. Sit ~1 m from the camera, upper body visible (shoulders + elbows), light from the front.
   The "Hand tracking" meter should be mostly green when your hands are up.
5. Check the corner of the camera view: it should say about **25-30 fps · browser GPU** (the
   overlay is drawn in the browser). "server" there plus a yellow note means the browser models
   did not load (`bash scripts/fetch_mediapipe_web.sh` missing, or no usable GPU): the overlay is
   then slower, recognition is the same.
   Close other heavy programs (training, video calls, the iSign keypoint extraction): the live sign path needs CPU. With
   full-frame-rate recognition (default) a word takes ~3-5 s to appear on a free CPU; on a busy
   CPU it can take 10 s and then falls back to the faster, less accurate live frames.
6. Keep the **/clips** page open in a second tab as the backup.
8. ⚙ Settings → **Sign model**: default **ISL-FS + iSign (fine-tuned, epoch 30)**; the old
   **Base (ISL-FS, epoch 84)** is the other choice. The installed models (all loaded at start; switching is
   instant and lasts until the server restarts). The top bar shows the active one (+ "LM" /
   "TTA" when the spelling LM or test-time augmentation is on). Use **Chrome**: Firefox shows
   "Use Chrome for smooth hand tracking" (its browser hand tracking is much slower).
7. Optional: ⚙ Settings → **Restrict to vocabulary** with the names you will sign (one per line,
   **Save list**). The top bar then shows a yellow **Vocabulary mode** label: say so in the demo,
   the result is then always one of the listed words.

## The 3-minute script
| Time | Who | What to do / say |
|---|---|---|
| 0:00 | Presenter | "At a bank or hospital counter, a Deaf person and a clerk who does not sign need to exchange names and short answers. India has very few certified ISL interpreters, so we built a two-way assistant that runs on an ordinary laptop, offline." |
| 0:20 | Presenter | Point at the screen: **left, green = the Signer** (camera with hand tracking, recognised words, status Waiting / Recording / Recognising), **right, blue = the Speaker** (live captions, status Listening / Transcribing), middle = the conversation (signer bubbles left in green, speaker bubbles right in blue), bottom = big **"Speaker says:"** captions for the Deaf person. |
| 0:30 | Signer | Tap quick phrase **"I am deaf, please speak clearly"** → the laptop says it aloud. |
| 0:45 | Clerk | Speaks: *"Hello, what is your name?"* → grey live caption, then the white final caption at the bottom + chat bubble. |
| 1:05 | Signer | Raise both hands above the elbows and fingerspell a short name **slowly** (e.g. a name that the model recognised in rehearsal). Lower the hands when done. Signer status: Recording → Recognising (a few seconds: every frame is processed) → Waiting; the name appears big under "Recognised words" and in a green bubble, and is spoken aloud (letters coloured by confidence). **🔊 Speak again** repeats it. |
| 1:30 | Presenter | If the name is slightly wrong: show **"Did you mean …?"** and tap *Yes*. Say honestly: "Live accuracy on new signers is our ongoing research; this model was trained on 3 news interpreters." |
| 1:50 | Clerk | Speaks: *"Please wait at counter three."* → caption. Signer taps **Thank you**. |
| 2:10 | Presenter | **⬆ Upload a signing video → get text and speech** (big green button in the Signer panel) → choose a short recording of a signed name (mp4/webm/mov, ≤ 60 s) → progress bar → the video plays with the hand skeleton, each word appears in the Signer panel's "Recognised words" and in the chat as "Signer (video)", and is spoken; the signer status shows "Recognising video" meanwhile. (Or open **/clips** → pick a ★ clip.) |
| 2:40 | Presenter | Show **Download .txt** (conversation record) and the Settings panel (caption size, dark/light). Close with the real numbers from PITCH.md. |

## Alphabet page (/alphabet)
Link **🔤 Alphabet** in the top bar. Shows A-Z as looping hand-and-arm skeletons (0.4x speed; the
signer's left hand orange, right hand violet, arms grey; no faces, no images). Click a letter for a
bigger view, a speed slider and the letter spoken aloud. Every example is a real ISL-FS clip, cut
with the official letter annotations (`app/alphabet.py`: typical length, train split, both hands
visible, steadiest hands). Say in the demo: *"these are real examples from the dataset; in fast
signing a hand shape can look a little different from a textbook chart."* If the page says the data
is not available, the laptop is missing `data/keypoints/isl_fs/` or the official letter files.

## Best demo clips (/clips page, marked ★)
| # | Clip id | True text | Predicted (/clips, final model) | Confidence |
|---|---|---|---|---|
| 1 | `4PoI7IMEJuM_seg001` | aksharalaksham | aksharalaksham ✓ | 100% |
| 2 | `k4-HKYojujU_seg001` | pani ki tanki | pani ki tanki ✓ | 100% |
| 3 | `i9BZgDiMRjQ_seg000` | patanjali | patanjali ✓ | 100% |
| 4 | `eaNUKzchSqQ_seg002` | armanali | armanali ✓ | 100% |
| 5 | `2bcHJjXr4oQ_seg000` | rwanda | rwanda ✓ | 100% |

These are standard-split TEST clips (never used for training), checked one by one through
`/api/recognize_clip` with the final model on 2026-12-17. They are listed first on /clips
(★) and pre-computed at server start, so they answer instantly. 146 of the 202 test clips
are recognised exactly by this model (beam search, results/demo_model_eval/final.predictions.csv).

## Threshold tuning (Settings panel ⚙, or `configs/demo.yaml` → `sign:`)
| Problem | Fix |
|---|---|
| Recording never starts | Raise hands higher (wrists above elbows); keep elbows in view; lower "Frames with raised hand to start" (5 → 3). Or press **● Record sign**. |
| Recording stops in the middle of a word | Increase "Stop after hands still" (1.0 → 1.5 s) and "Stop after hands down" (0.8 → 1.2 s). |
| Long pause before the result | Lower "Stop after hands down" (0.8 → 0.5 s). |
| Extra letters at the end | Lower your hands quickly and fully after the last letter. |
| "No hands seen" | Better light, plain background, hands inside the frame. |
| Words are garbled | Check that the status line says "recognition: full 30 fps" (⚙ Full-frame-rate recognition on). Sign slower; close other programs. |
| Result takes too long | Close other programs (the full-rate path needs CPU). It falls back to the live frames after `sign.full_rate_timeout_s` (10 s). For instant (less accurate) results switch ⚙ Full-frame-rate recognition off. |
| A false letter at the start / the last letter is missing | `sign.pad_before_s` (0) / `sign.pad_after_s` (0.3 s) in `configs/demo.yaml`, then restart. |
| Captions start late / cut words | `speech.end_silence_s` in `configs/demo.yaml` (0.8 s); speak in one go; or use **🎤 Hold to talk**. |
| Captions pick up room noise | `speech.webrtc_aggressiveness: 3` in `configs/demo.yaml`, then restart. |

## Backup plan
1. **Webcam fails / live recognition is poor** → **⬆ Upload a signing video** with a pre-recorded clip of
   the name, or the **/clips** page (always works: test-set videos through the same MediaPipe +
   model pipeline). Link "Backup: test clips" at the top.
2. **VAD misbehaves (captions never start or never end)** → hold **🎤 Hold to talk** while
   speaking, release when done.
3. **Automatic sign start fails** → **● Record sign**, sign, then **■ Stop recording**.
4. **No voice output** → the browser voice is used first; if Chrome has none, the server's
   offline voice (pyttsx3) plays instead (automatic).
5. **Server stopped** → `bash scripts/run_demo.sh` (it also restarts itself after a crash;
   log: `logs/demo_server.log`). The page reconnects by itself.
