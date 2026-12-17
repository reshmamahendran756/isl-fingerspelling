# DEMO.md – Two-way ISL Conversation (3-minute demo)

## Before the demo (5 minutes)
1. Start: `bash scripts/run_demo.sh` → open **http://localhost:8000** in **Chrome**.
   (Everything runs offline on the laptop CPU. Stop with `bash scripts/run_demo.sh stop`.)
2. Allow camera + microphone when Chrome asks (once).
3. Check the top bar: **● Sign** and **● Speech** must be green.
4. Sit ~1 m from the camera, upper body visible (shoulders + elbows), light from the front.
   The "Hand tracking" meter should be mostly green when your hands are up.
5. Close other heavy programs (training, video calls): the live sign path needs CPU.
6. Keep the **/clips** page open in a second tab as the backup.

## The 3-minute script
| Time | Who | What to do / say |
|---|---|---|
| 0:00 | Presenter | "At a bank or hospital counter, a Deaf person and a clerk who does not sign need to exchange names and short answers. India has very few certified ISL interpreters, so we built a two-way assistant that runs on an ordinary laptop, offline." |
| 0:20 | Presenter | Point at the screen: left = camera with hand tracking, right = conversation, bottom = big captions for the Deaf person. |
| 0:30 | Signer | Tap quick phrase **"I am deaf, please speak clearly"** → the laptop says it aloud. |
| 0:45 | Clerk | Speaks: *"Hello, what is your name?"* → grey live caption, then the white final caption at the bottom + chat bubble. |
| 1:05 | Signer | Raise both hands above the elbows and fingerspell a short name **slowly** (e.g. a name that the model recognised in rehearsal). Lower the hands when done. Badge: Recording → Recognising → ✓ name. The name is spoken aloud; letters appear coloured by confidence. |
| 1:30 | Presenter | If the name is slightly wrong: show **"Did you mean …?"** and tap *Yes*. Say honestly: "Live accuracy on new signers is our ongoing research; this model was trained on 3 news interpreters." |
| 1:50 | Clerk | Speaks: *"Please wait at counter three."* → caption. Signer taps **Thank you**. |
| 2:10 | Presenter | Open **/clips** → pick a ★ clip → it plays, gets recognised through the same pipeline, true vs predicted shown and spoken. |
| 2:40 | Presenter | Show **Download .txt** (conversation record) and the Settings panel (caption size, dark/light). Close with the real numbers from PITCH.md. |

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
| Words are garbled | Sign slower; check the fps shown under the buttons (should be ≥ 15). Close other programs. |
| Captions start late / cut words | `speech.end_silence_s` in `configs/demo.yaml` (0.8 s); speak in one go; or use **🎤 Hold to talk**. |
| Captions pick up room noise | `speech.webrtc_aggressiveness: 3` in `configs/demo.yaml`, then restart. |

## Backup plan
1. **Webcam fails / live recognition is poor** → the **/clips** page (always works: test-set
   videos through the same MediaPipe + model pipeline). Link "Backup: test clips" at the top.
2. **VAD misbehaves (captions never start or never end)** → hold **🎤 Hold to talk** while
   speaking, release when done.
3. **Automatic sign start fails** → **● Record sign**, sign, then **■ Stop recording**.
4. **No voice output** → the browser voice is used first; if Chrome has none, the server's
   offline voice (pyttsx3) plays instead (automatic).
5. **Server stopped** → `bash scripts/run_demo.sh` (it also restarts itself after a crash;
   log: `logs/demo_server.log`). The page reconnects by itself.
