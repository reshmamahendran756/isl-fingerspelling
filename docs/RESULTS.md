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
> the paper needs mean ± std over 3 seeds. Signer-independent results are not run yet.

### Planned (not run yet)
| Model | standard (3 seeds) | signer-independent (mean of 3 folds × 3 seeds) | real-world |
|---|---|---|---|
| MLP-BiLSTM (GPU, `configs/baseline_mlp.yaml`) | not run yet | not run yet | not run yet |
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

## 5. Speed
| Measure | Value | Source |
|---|---|---|
| FLOPs per training epoch: MLP-BiLSTM / Conformer | 1.056 / 4.089 TFLOP | `results/speed/flops.md` |
| Where an epoch's time goes (CPU threads) | see file | `results/speed/profile_mlp_bilstm.md` |
| Test-set evaluation, final model, laptop CPU (202 clips) | 25.2 s | `results/demo_model_eval/final.json` |
