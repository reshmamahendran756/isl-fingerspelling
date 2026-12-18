# Results

**Rule:** every number here comes from a real run and the file it was read from is named
next to it. Nothing is estimated or copied from a paper. If a result does not exist yet,
it says *not run yet*.

CER = (substitutions + deletions + insertions) / reference characters, lowercased, space
counted. Letter accuracy = 1 − CER. "Greedy" and "beam" are the two decoding methods
(beam width 10). See [ARCHITECTURE.md](ARCHITECTURE.md#5-decoding-srcutilsmetricspy).

## 1. Recognition on ISL-FS

### MLP-BiLSTM baseline, `standard` split, 1 seed, laptop CPU (the current demo model)
| Checkpoint | Test clips | Greedy CER | Beam CER | Letter accuracy (beam) | Exact words (beam) | Source |
|---|---|---|---|---|---|---|
| epoch 32 (mid-training) | 202 | 0.0651 | 0.0629 | 93.7% | – | `results/demo_model_eval/epoch32.json` |
| **epoch 84 (final, early-stopped at 104)** | **202** | **0.0332** | **0.0332** | **96.7%** | 146 / 202 | `results/demo_model_eval/final.json`, `final.predictions.csv` |

Validation CER (greedy) of the final checkpoint: 0.0396. 1,712,668 parameters; 140.2 minutes
of training on the laptop CPU (`results/runs/baseline_mlp_laptop/standard/seed0/metrics.json`;
only `metrics.json` and `run_info.json` of each run are in git).

> **Important:** the `standard` split uses the **same 3 signers in train and test**
> (different videos). This is **not** a result on new signers, and it is a **single seed**:
> the paper needs mean ± std over 3 seeds. Signer-independent: only fold 3 (= official_signer), 1 seed, section 4e.

### Planned (not run yet)
| Model | standard (3 seeds) | signer-independent (mean of 3 folds × 3 seeds) | real-world |
|---|---|---|---|
| MLP-BiLSTM (GPU, `configs/baseline_mlp.yaml`) | not run yet | not run yet | not run yet |
| MLP-BiLSTM base, seed 0, laptop | 0.0332 (beam) | official_signer = fold 3: 0.0904 beam, 0.0732 beam + LM (section 4e); folds 1, 2 not run yet | not run yet |
| MLP-BiLSTM base + frame loss 0.3, seed 0 (`configs/baseline_mlp_frameloss.yaml`) | – | prepared, not run yet | – |
| HandReader-KP | not run yet | fold 3 / official_signer: not run yet | not run yet |
| Two-hand Conformer (ours) | not run yet | not run yet | not run yet |

HandReader-KP 1-epoch pipeline check (not a result): it trains and tests end to end; after
1 epoch it still outputs only blanks (greedy CER 1.0, beam 0.903;
`results/runs/handreader_kp_1epoch/standard/seed0/metrics.json`).

## 2. Overfit tests (can the model memorise 10 clips? a sanity check, not a result)
| Model | Parameters | Greedy CER | Beam CER | Source |
|---|---|---|---|---|
| Tiny BiGRU (Phase 3) | 534,556 | 0.0 | 0.0 | `results/overfit/run_info.json` |
| Two-hand Conformer | 2,420,828 | 0.0 | 0.0 | `results/overfit_twohand/run_info.json` |
| Two-hand Conformer + frame loss (λ = 0.5) | 2,426,232 | 0.0 | 0.0 | `results/overfit_twohand_frameloss/run_info.json` |

## 3. Keypoint quality (all 1,308 ISL-FS videos, 127,348 frames)
| Measure | Value | Source |
|---|---|---|
| Frames with at least one hand missing | 6.28% (right 4.82%, left 1.63%) | `results/keypoints/summary.md` |
| … when the hands are closest (< 0.1 shoulder widths) | 21.97% | same |
| … when the hands are clearly apart (0.5-0.75) | 3.49% | same |
| Gaps of ≤ 5 frames | 96.4% of gaps | same |
| Hand-swap fix | 677 frames changed (0.53%) | `results/preprocess/summary.md` |
| Gap interpolation (≤ 5 frames) | 6,657 of 8,211 missing hand-frames filled (81.1%) | same |

## 4. Live demo pipeline (final MLP-BiLSTM, standard-split test clips)
| What | Result | Source |
|---|---|---|
| 10 random test videos, MediaPipe run on the video file | beam CER 0.0364, greedy 0.0273, 7/10 exact | `results/demo_infer/final/summary.json` |
| Frame-rate effect (20 test clips) | beam CER 0.079 @ 30 fps, 0.083 @ 20 fps, 0.096 @ 10 fps | `results/demo_live_sim/final/summary.json` |
| Browser end-to-end, fake webcam = test video (3 clips, full-frame-rate path, 2026-12-17) | raebareli ✓, antigua ✓, pragyan ✓ (old low-fps path in the same run: raebareli ✓, "antiggua", "pragran") | `results/demo_tests/e2e_results.json` |
| Sign → text delay after the word ends | old low-fps path 0.09-0.22 s; full-frame-rate path 2.9-5.0 s (CPU free; see 4b) | same |
| Speech → final caption delay (Whisper base) | 3.4 s in the offline run (1.9 s in an earlier normal run, `MORNING.md`) | same |
| Repeatability: one clip looped 5 min as the webcam, CPU free | 48/48 exactly right | `results/demo_tests/soak_final_sign_only.json` |
| Whisper **small** instead of base | 14.8 s caption delay → base kept | `OVERNIGHT_LOG.md` |

These clips come from the `standard` test set (signers seen in training). Accuracy on
**new, live signers is not evaluated yet**.

## 4b. Full-frame-rate live recognition (2026-12-17)
**Why:** live, the server only processes the newest webcam frame, so a busy laptop sees few
frames per word (the user saw "6.0 fps processed, MediaPipe 158 ms"): short words then get
~6 frames, while the model was trained on 30 fps video. **Now** the browser records the camera
at 30 fps (MediaRecorder) and, when a word ends, uploads that part; MediaPipe runs on every
frame (3 threads), like the training data. Details: [ARCHITECTURE.md](ARCHITECTURE.md#7-the-demo-app-app-settings-in-configsdemoyaml).

Same 3 standard-split test clips played as a fake webcam, 2 runs each, final settings
(padding 0 s before / 0.3 s after, 10 s deadline). "Loaded" = 12 busy processes on the 12-thread
laptop (an extreme case). Written by `python -m tools.compare_live_modes`.

| CPU | Path | Exact words | CER | Frames per word | Median delay after the word | Fell back (timeout) | Source |
|---|---|---|---|---|---|---|---|
| free | old: low-fps overlay frames | 4/6 | 0.0435 | 39.8 | 0.13 s | – | `results/demo_tests/live_modes_idle_final.md` |
| free | **full frame rate** | **5/6** | **0.0217** | **84.0** | 3.4 s | 0/6 | same |
| loaded | old: low-fps overlay frames | 2/6 | 0.1739 | 14.2 | 0.65 s | – | `results/demo_tests/live_modes_loaded_final.md` |
| loaded | **full frame rate** | **4/6** | **0.1087** | 54.0 | 11.5 s | 3/6 | same |

- Under load, every full-rate word that finished in time was exactly right (3/3); the 3 that
  hit the 10 s deadline fell back to the low-fps result (same quality as the old path).
- The **old code** itself (before this change, overlay frames 640 px wide), same clips:
  33-66 frames per word with the CPU free, 12-23 under load, where it gave "puglan", "pagla",
  "raebarli" (`results/demo_tests/live_before_old_code.json`).
- **Padding** (seconds of video added around the detected word), CPU free: 0.3 s before +
  0.3 s after gave "epragyan" in 2/2 runs (4/6 exact, `live_modes_idle_pad03_both.md`); 0 s
  before + 0.3 s after: 5/6 (above). Under load, 0 s after cut the last letter ("antigu",
  "pragya"; `live_modes_loaded_pad0.md`). Hence the default 0 s before / 0.3 s after.
  (`live_modes_loaded_pad0.md` and `live_modes_loaded_pre0_post03.md` were measured before
  the 10 s deadline existed, so their delays are longer and some words timed out in the test.)
- Splitting the word over 3 MediaPipe threads: ~2.5× faster. Without a warm-up overlap 1 of 4
  clips changed ("rwanda" → "rwamda"); with 0.35 s warm-up per part, 4/4 matched one tracker.

### Uploaded videos (same pipeline, every frame)
| Clips | Result | Time (upload + processing, CPU free) | Source |
|---|---|---|---|
| 3 standard-split test clips (mp4) | raebareli ✓, antigua ✓, pragyan ✓ (1 word each) | 6.4-10.4 s | `results/demo_tests/e2e_results.json` (`upload_videos`) |
| Error cases | .txt → "wrong file type"; black video → "no hands"; 61 s video → "too long" | – | same (`upload_errors`) |

**Vocabulary mode** results are not accuracy: with a short list the answer is always a
list word. It is a demo aid, labelled "Vocabulary mode" in the app.

## 4c. Overnight 2026-12-18: spelling LM, TTA, signer framing (chosen on ISL-FS VALIDATION)
All choices below use the standard split's **validation** set only (101 clips, ~1,390
letters: 0.001 CER ≈ 1.4 letters, so small differences are noise). Model = epoch-84 demo model.

**Character LM + shallow fusion** (`tools/compare_decoding.py`, `results/lm/decoding_epoch84_val.json`;
grid: 3 LM variants × α {0.1, 0.2, 0.3, 0.5, 0.7, 1.0} × β {0, 0.5, 1, 2, 3}):

| Decoding (val) | CER | Exact words |
|---|---|---|
| greedy | 0.0396 | – |
| beam 10 | 0.0405 | 69/101 |
| beam 10 + LM "all" (ISL-FS train + iSign + names/places), α 0.7, β 2 (**chosen**) | **0.0315** | 75/101 |
| best with the ISL-FS-train-only LM (α 0.3, β 1) | 0.036 | – |

The whole region α 0.5–0.7, β 1–3 of the "all" LM gives 0.0315–0.0342 (not a lucky point).
LM text sources and overlap with val/test: `results/lm/corpus_stats.json` (16/101 val texts
occur verbatim in the iSign labels, 20/101 in ISL-FS train).

**Test-time augmentation** (speeds 0.9/1.0/1.1; `results/lm/decoding_epoch84_tta_*_val.json`):

| TTA (val) | greedy | beam | beam + LM (α 0.7, β 2) |
|---|---|---|---|
| none | 0.0396 | 0.0405 | **0.0315** |
| mean of log-probabilities | 0.0432 | 0.0396 | 0.0351 |
| mean of probabilities | 0.0405 | 0.0378 | 0.0387 |

TTA costs 30 → 80 ms per clip but is worse together with the LM → **off**.

**Signer framing** (`tools/eval_framing.py`, `results/framing/val_framing.md`): validation videos
shrunk onto a grey 1280x720 canvas (signer height = scale × 720 px), Holistic on every frame,
beam search without LM.

| Signer height (val) | No crop | Crop (zoom ≥ 1.25) | Crop only if zoom ≥ 3 (**chosen**) |
|---|---|---|---|
| 1.0 (desk) | 0.0414 | 0.0423 | 0.0414 (no clip cropped) |
| 0.5 | 0.0405 | 0.0369 | 0.0369 |
| 0.3 (far) | 0.0432 | 0.0396 | 0.0396 |

A hand was found in 99.9 % of frames in every condition. Original ISL-FS clips are never
cropped (1/101 would zoom 1.26 < 3).

**iSign keypoint quality filter** (`results/isign_fs/keypoint_quality.md`): a hand is missing in
7.65 % (300 px clips) / 8.81 % (larger) of iSign segment frames vs 6.28 % for ISL-FS. Filter
"a hand missing in ≤ 40 % of frames": 97.3 % of iSign segments pass, 99.5 % of ISL-FS videos
would; 252 of the 9,156 training segments dropped.

## 4d. Overnight 2026-12-18: ISL-FS + iSign fine-tune and the new demo default
Fine-tune from the epoch-84 model on ISL-FS train + 8,904 iSign segments (weight 0.5, frame
loss 0.3 on ISL-FS clips, lr 2e-4 with plateau halving, laptop CPU, 2 threads):
38 epochs, 176 min, early stop; best epoch **30**, val greedy CER **0.0351** (start 0.0396).
`results/runs/finetune_isign/standard/seed0/metrics.json` (log.csv local).

**Choice on VALIDATION** (`results/overnight/val_comparison.md`; LM grid α {0.3, 0.5, 0.7, 1.0} ×
β {1, 2, 3} for every row):

| Model | TTA | LM | CER greedy | CER beam | Exact (beam) |
|---|---|---|---|---|---|
| epoch 84 (old default) | none | no | 0.0396 | 0.0405 | 69/101 |
| epoch 84 | none | α 0.7 β 2 | 0.0396 | 0.0315 | 75/101 |
| epoch 84 | mean log-prob / prob | best α β | 0.0432 / 0.0405 | 0.0342 / 0.0333 | 74 / 74 |
| fine-tune ep 30 | none | no | 0.0351 | 0.0342 | 73/101 |
| **fine-tune ep 30 (new default)** | none | **α 0.3 β 2** | 0.0351 | **0.0270** | **78/101** |
| fine-tune ep 30 | mean log-prob / prob | α 0.3 β 2 | 0.0396 / 0.0387 | 0.0288 / 0.0288 | 77 / 76 |

**TEST** (202 clips, run ONCE after the choice was fixed; `results/overnight/test_old_vs_new.md`):

| | Model | Decoding | CER greedy | CER beam | Exact (beam) | Letter acc. (beam) |
|---|---|---|---|---|---|---|
| old default | epoch 84 | beam 10 | 0.0332 | 0.0332 | 146/202 | 96.7 % |
| **new default** | fine-tune ep 30 | beam 10 + LM α 0.3 β 2 | **0.0252** | **0.0204** | **162/202** | **98.0 %** |

Information only (after the choice): epoch 84 + its LM 0.0306; fine-tune without LM 0.0252 —
both the iSign fine-tune and the LM help. Same 3 signers in train and test (standard split),
1 seed: not a new-signer result.

## 4e. Signer-independent: official signer split (= fold 3), ISL-FS only (2026-12-18)
MLP-BiLSTM, base config (= the epoch-84 model's settings, word-level CTC only), seed 0,
trained from scratch on the laptop CPU with a **time budget** (08:12–09:25): stopped after
epoch 75, best epoch 69 on the fold's validation CER (0.0543; val = held-out videos of the
two TRAINING signers), so it had **not converged** (val was still improving). Test = all 496
clips of signer_02, never seen in training. LM: α 0.7, β 2.0 from STANDARD validation; the
fold's LM uses only the fold's train texts + iSign labels + public names.
(`results/signer_independent/summary_laptop.md`, `eval_laptop.json`;
run: `results/runs/baseline_mlp_laptop/signer_independent_fold3/seed0/metrics.json`.)

| Split | Test clips | Greedy CER (exact) | Beam CER (exact) | Beam + LM CER (exact) |
|---|---|---|---|---|
| **official_signer = fold 3** (test signer_02, unseen) | 496 | 0.0935 (190) | 0.0904 (194) | **0.0732** (257) |
| standard (same 3 signers in train and test) | 202 | 0.0332 (147) | 0.0332 (146) | 0.0306 (148) |
| *Published ISL-FS-Dense keypoint MLP-BiLSTM, official signer split* | *498* | *14.3 % (decoding not stated)* | | |

- New signer vs seen signers: beam CER 0.0332 → 0.0904 (2.7× the errors).
- Our fold-3 number is LOWER than the published 14.3 %, but the set-ups differ: they used
  frame-level letter labels + word labels (we: word CTC only), RTMPose keypoints (we:
  MediaPipe), unknown layer sizes / training / decoding; we drop 2 digit clips (496 vs 498)
  and collapse double spaces. One seed, and our run was cut by time (not converged).
- The LM gain on fold 3 (0.0904 → 0.0732) is partly verbatim overlap: of the 496 test
  texts, 68 appear in the iSign labels, 55 in the fold's train texts, 49 in the name lists
  (`results/lm/corpus_stats_signer_independent_fold3.json`).
- `metrics.json` of the run (batched test inside training) says greedy 0.0934 / beam 0.0902;
  the table uses the evaluation tool (clip by clip, same as the demo); difference ≈ 1 letter.
- **Not run yet:** folds 1 and 2 (so no mean over 3 folds), the frame-loss λ 0.3 variant,
  3 seeds. Estimated ~3 h laptop CPU for folds 1+2 (`bash scripts/run_signer_folds.sh`, which
  skips the finished fold 3) or the Kaggle notebook (`RUN_SIGNER_FOLDS`).

## 5. Speed
| Measure | Value | Source |
|---|---|---|
| FLOPs per training epoch: MLP-BiLSTM / Conformer | 1.056 / 4.089 TFLOP | `results/speed/flops.md` |
| Where an epoch's time goes (CPU threads) | see file | `results/speed/profile_mlp_bilstm.md` |
| Test-set evaluation, final model, laptop CPU (202 clips) | 25.2 s | `results/demo_model_eval/final.json` |
