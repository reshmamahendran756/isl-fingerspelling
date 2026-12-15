# Phase 5 summary: our two-hand-aware Conformer (status 2026-12-15)

**Status: model written and tested; it can memorise 10 clips (overfit test). Full training
has NOT been started** (waiting for the authors' OK). No CER on real test data exists yet.

## 1. The model (`src/models/twohand_conformer.py`, `configs/twohand_conformer.yaml`)
- **Input:** the 255 features per frame from our preprocessing (positions + velocities of
  54 points, 37 two-hand features, 2 hand-present flags).
- **Two-hand-aware input layer:** each part is embedded separately (left hand, right
  hand, body pose, two-hand features) and then fused into one 192-number vector per frame.
  Both hands share one small embedding network, plus a learned "left"/"right" vector.
  A missing hand is replaced by a learned "hand missing" vector, not by its zeros.
- **Conformer encoder:** 4 blocks, each = feed-forward, self-attention (every frame
  looks at all frames: long-range context), convolution over 15 neighbouring frames
  (short movements; one letter lasts about 8.5 frames), feed-forward. 2.42 M parameters
  (MLP-BiLSTM: 1.71 M).
- **Output:** CTC over blank, space, a-z (as the baselines). Optional second head for the
  frame-level letter loss.

**Every part is switchable in the config** (for the Phase 6 ablations):

| Part | Config key | Default |
|---|---|---|
| normalisation | `preprocess.normalize` | on |
| two-hand features | `preprocess.two_hand_features` | on |
| hand-swap fix | `preprocess.swap_fix` | on |
| gap interpolation | `preprocess.interpolate` (`max_gap` 5) | on |
| missing-hand mask (learned token) | `model.missing_hand_token` | on |
| hand dropout (augmentation) | `augment.hand_dropout.p` | 0.3 |
| frame-level letter loss | `train.frame_loss_weight` (lambda) | 0 (off) |
| per-part embedding | `model.part_embedding` | on |
| shared hand encoder | `model.shared_hand_encoder` | on |

Training settings (our choice, not tuned yet): AdamW, lr 5e-4 with a 5-epoch warm-up,
weight decay 0.01, batch 32, early stopping on validation CER (patience 25, min 30
epochs, max 200), learning rate halved after 8 epochs without improvement.

**Frame-level letter loss (also usable by MLP-BiLSTM):** loss = CTC + lambda × cross-entropy
between a second output head and the official letter of each frame (frames without a
letter are skipped). lambda > 0 switches on the letter labels and the frame head by itself.
Default 0; the baseline runs do not use it.

## 2. Did it work?
- **Tests:** 61 pass (`python -m pytest tests -q`). New in `tests/test_phase5.py`: the
  feature column groups match the real feature code (8 setting combinations); for all 8
  combinations of the 3 model switches the output has the right shape and padding does
  not change real frames; with the missing-hand token on, the numbers in a lost hand's
  columns have no effect (and with it off, they do); the frame head works.
- **Overfit test (10 training clips, no augmentation, no dropout):**

| Run | Greedy CER | Beam CER | First step at CER 0 | Time (laptop CPU) | Folder |
|---|---|---|---|---|---|
| Conformer | 0.0 | 0.0 | 100 | 134 s | `results/overfit_twohand/` |
| Conformer + frame loss (lambda 0.5) | 0.0 | 0.0 | 100 | 134 s | `results/overfit_twohand_frameloss/` |
| (Phase 3: tiny BiGRU, for comparison) | 0.0 | 0.0 | | | `results/overfit/` |

  The model and both training paths (with and without the frame loss) can learn.
  This says nothing yet about generalisation.

## 3. Time per epoch
**Measured on the laptop CPU** (standard split, `results/speed/profile_twohand_conformer.md`):

| Model | 2 threads | 8 threads |
|---|---|---|
| MLP-BiLSTM | 73.3 s | 154.6 s |
| Two-hand Conformer | 95.8 s | 140.3 s |

Data loading (with all augmentations and two-hand features) takes 2.25 s of the 95.8 s.

**Kaggle T4 GPU: ESTIMATE, not a measurement** (`results/speed/flops.md`). One training
epoch of the Conformer needs 4.09 TFLOP of arithmetic (MLP-BiLSTM: 1.06, so about 3.9×).
At 10-30 % of the T4's peak speed (8.1 TFLOP/s; small models rarely get more) that is
**about 1.7-5.1 s of GPU compute per epoch**. Data loading runs on the CPU and took 2.25 s
on the laptop (Kaggle's CPU may be slower). So we expect **roughly 4-8 s per epoch**.
For example, a run of 100 epochs would then take about 7-13 minutes; how many epochs a run
needs is not known yet.

**The real number** will come from the first Kaggle session: the notebook first runs
2 timing epochs of this model (nothing is trained or kept;
`logs/twohand_conformer_timing_kaggle.log` in `results_for_laptop.zip`).

## 4. Open decisions for the authors
1. Start full training of the Conformer (standard + 3 folds × 3 seeds, like MLP-BiLSTM)
   once the baseline runs are back?
2. Frame loss: try lambda > 0 (e.g. 0.5) for our model? The published ISL-FS-Dense
   models use frame + word labels, so this would make the comparison fairer.
3. The size (4 blocks, 192 wide) and training settings are a first choice. Tune a little on
   the validation set of the standard split before the full runs?
