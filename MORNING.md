# Good morning: overnight result (2026-12-18)

Full log: `OVERNIGHT_LOG.md`. Checklist: `PROGRESS.md`. Tags: `night-start` (63fbac7, before) and
`night-done` (after). Everything is committed locally and **nothing is pushed**.

## 1. Is the server running?
Yes, at **http://localhost:8000** (open it in **Chrome**). The backup page is http://localhost:8000/clips.
It was started at 03:45 with `bash scripts/run_demo.sh`. A watchdog restarts the server if it
crashes; the log is `logs/demo_server.log`. Quick check:
`curl -s localhost:8000/api/health` should show `"model_key":"isign"` and `"lm":true`.

## 2. Accuracy: old default vs new default (ISL-FS `standard` split)
Every choice was made on the **validation** set (`results/overnight/val_comparison.md`).
The test set was run **once**, after the choice (`results/overnight/test_old_vs_new.md`).

| | Model | Decoding | Val CER (beam) | **Test CER greedy** | **Test CER beam** | Exact words (test) |
|---|---|---|---|---|---|---|
| old default | epoch 84 (ISL-FS only) | beam 10 | 0.0405 | 0.0332 | 0.0332 | 146/202 |
| **new default** | ISL-FS + iSign fine-tune, epoch 30 | beam 10 + spelling LM (α 0.3, β 2) | **0.0270** | **0.0252** | **0.0204** | **162/202** |

Letter accuracy on test (beam) went from 96.7 % to 98.0 %. Both parts help. These two rows
are for information only and were not used to choose: epoch 84 + LM gives 0.0306, and the
fine-tune without the LM gives 0.0252.
⚠️ These are one seed on the standard split, with the same 3 signers in train and test.
This is **not** a result on new signers.

## 3. What is ON
- **Model:** "ISL-FS + iSign (fine-tuned, epoch 30)", file `models/demo_model_isign.pt`.
  - It was fine-tuned from epoch 84 on ISL-FS train plus 8,904 iSign segments (weight 0.5, frame loss 0.3).
  - The run took 38 epochs (176 min) and stopped early; the best epoch is 30.
  - The old model is still available: ⚙ Settings → Sign model → "Base (ISL-FS, epoch 84)". The choice lasts until the next restart.
- **Spelling LM:** ON for both models (character 5-gram from ISL-FS train, iSign and Indian names/places).
  - Fine-tuned model: α 0.3, β 2. Base model: α 0.7, β 2.
- **Signer framing crop:** ON, but only when the signer is small in the frame (zoom ≥ 3).
  - A normal desk webcam is not cropped.
  - On validation, a signer at half height went from 0.0405 to 0.0369, and a far signer (30 % height) from 0.0432 to 0.0396.
- **Webcam** asks for 1280x720@30, then 640x480, then anything. The real resolution is logged ("webcam: WxH at fps").
- **TTA (0.9/1.0/1.1 speeds):** OFF. It was worse with the LM on validation for both models (fine-tune 0.0288 vs 0.0270).

## 4. What failed or needed a fix overnight (all fixed; details in OVERNIGHT_LOG.md)
- **Fine-tune early stopping was too strict.** It caused 3 stops or restarts:
  - min_epochs/patience were changed;
  - the LR scheduler was frozen until min_epochs, so `lr_schedule_start` was added;
  - "bad epochs" were counted from epoch 0, so `patience_after_min_epochs` was added.
  - The run resumed from `last.pt` each time; about 10–20 min were lost in total.
  - The test numbers the run printed at the epoch-12 stop belonged to the unchanged starting weights. They were not used (renamed, kept local).
- **The Firefox note** ("Use Chrome for smooth hand tracking") is not browser-tested, because there is no Firefox in Playwright here.
- **The live low-fps fallback** still varies from run to run (e.g. "praguan", "aebareli"). The default full-frame-rate path gave the exact words in the tests.
- **Fake webcam resolution:** it gives 640x480, so the 1280x720 request is only tested through its fallback.

## 5. iSign (Hugging Face) data
- **Files:** 7,682 iSign clip keypoint files, 0 empty, 0 failed. 19 zero-byte files were deleted and re-extracted.
- **Segments:** all 9,156 usable fingerspelling segments have keypoints; handedness check 99.3 %.
- **Quality filter** (drop a segment if a hand is missing in > 40 % of its frames):
  - 252 dropped, **8,904 kept**, so the train set is 994 ISL-FS + 8,904 iSign = 9,898;
  - a hand is missing in 7.65 % / 8.81 % of iSign frames, vs 6.28 % for ISL-FS.

## 6. Check these 3 things first in Chrome
1. **Top bar:** it shows "ISL-FS + iSign (fine-tuned, epoch 30)" with "LM".
   - Allow the camera, then look in `logs/demo_server.log` for the line `webcam: ... (asked 1280x720@30)`. It shows the real resolution of your webcam.
2. **Sign a name slowly** (e.g. raebareli or pragyan): the word appears in the Signer panel and is spoken aloud.
   - Then ⚙ Settings → Sign model → Base and sign it again to compare.
   - Switch back to the fine-tuned model afterwards.
3. **Upload a video and test the other panel:**
   - Upload a video (also try one where you stand far from the camera; the log line `signer framing: (x, y, w, h)` means it was cropped).
   - Open the **/alphabet** page.
   - Speak one sentence and check that the caption appears in the Speaker panel.

## 7. Commands
Restart the demo (or start it after a reboot):
```bash
bash scripts/run_demo.sh          # stop: bash scripts/run_demo.sh stop
```
Push (I did not push anything):
```bash
git push origin main
git push origin night-start night-done
```
