# Phase 4 summary: baselines (status 2026-12-15)

**Status: code ready and tested; the training runs are NOT finished yet.** No baseline
CER is reported below because no full run has finished. Every number here comes from a
run saved under `results/` (see the file named next to it).

## 1. What the two baselines are

**MLP-BiLSTM** (our re-implementation of the ISL-FS-Dense keypoint model;
`src/models/mlp_bilstm.py`, `configs/baseline_mlp.yaml`)
- Per frame, a small MLP (2 layers of 256) turns the keypoint features into a vector. A
  2-layer BiLSTM (192 per direction) reads the whole clip forwards and backwards. A
  linear layer gives a score for each symbol (blank, space, a-z), trained with CTC on
  the word only. 1.71 M parameters.
- **Layer sizes are our own choice.** The ISL-FS-Dense paper (ICPR 2026) is not public
  yet, and the earlier ISL-FS paper (WSLP 2025) has no MLP-BiLSTM model, so we could not
  copy their sizes.
- "Baseline mode" input: shoulder normalisation and velocities ON. Two-hand features,
  hand-swap fix, gap interpolation and hand dropout OFF. The generic augmentations
  (speed, rotate, scale, shift, jitter, mirror, time mask) stay ON, because our own model
  will use them too, so the comparison isolates our two-hand ideas.
- Training: AdamW (lr 1e-3), batch 32. Early stopping on validation CER (patience 20,
  but never before epoch 30, because CTC models output only blanks at first). The
  learning rate is halved after 8 epochs without improvement. The best checkpoint is
  then tested with greedy and beam-search (width 10) decoding.

**HandReader-KP** (ai-forever/HandReader, keypoint-only model; adapter
`src/baselines/handreader_kp.py`, `configs/handreader_kp.yaml`)
- It is THEIR model, preprocessing and augmentation code, loaded from
  `baselines/HandReader` (commit 77d390d), with their settings: AdamW lr 1e-4, batch 4,
  100 epochs, learning-rate drops at epochs 25 and 40, best validation checkpoint.
  9.10 M parameters. It sees raw MediaPipe keypoints (x, y, z), with none of our
  preprocessing.
- Changed by us: our vocabulary, our splits and seeds, and our test protocol. Their
  augmentations needed the albumentations package; we gave them a 20-line stand-in for
  its base class instead of installing it (it can break the OpenCV that MediaPipe needs).

## 2. Did it work?
- 36 unit tests pass (`python -m pytest tests -q`). They include the leak check on all 4
  splits, a deliberately leaked split that must fail, and a check that `data/realworld`
  is refused.
- Resume after an interruption was tested: a run stopped after epoch 1 continued at
  epoch 2.
- **HandReader 1-epoch check (standard split):** it trains, saves checkpoints and tests
  end to end. After 1 epoch it still outputs only blanks (greedy CER 1.0, beam CER 0.903).
  That is normal for a CTC model this early, not a result
  (`results/runs/handreader_kp_1epoch/standard/seed0/metrics.json`).

## 3. Time (details: `results/phase4_timing.md`)
- MLP-BiLSTM on this laptop: about 82 s per epoch (standard split). All 12 runs
  (4 splits × 3 seeds) would take roughly 7 to 23 hours, depending on how many epochs
  early stopping allows. That is not known until the first run ends.
- HandReader-KP: about 674 s per epoch (measured while the MLP run shared the CPU). With
  100 epochs × 12 runs, that is more than 100 hours on the CPU.
- **Both need a GPU:** `notebooks/train_colab.ipynb` (Colab or Kaggle; checkpoints go
  to Google Drive, and the notebook resumes after a timeout).
- Running now on the laptop: MLP-BiLSTM, standard split, seed 0 (log:
  `logs/baseline_mlp.log`). It shows how many epochs a run really needs, and gives the
  first real number.

## 4. Baseline results
`results/baselines.csv` is written by `python -m src.aggregate_results ...` once runs
finish.

| Model | Standard CER (greedy / beam) | Signer-independent CER, mean of 3 folds (greedy / beam) |
|---|---|---|
| MLP-BiLSTM (ours, word CTC only) | pending | pending |
| HandReader-KP | pending (full training not approved yet) | pending |
| *Published* MLP-BiLSTM, ISL-FS-Dense (frame + word labels) | *5.1 %* | *14.3 %* |

The published numbers come from the ISL-FS project page
(https://kirandevraj.github.io/ISL-Fingerspelling/, table "MLP-BiLSTM | Keypoint |
Frame + Word"). They are not from our runs.

## 5. How to compare with the published numbers (to fill in when results exist)
Our numbers will probably be **worse**, and not fully comparable:
- **Supervision:** they also trained with frame-level letter labels (ISL-FS-Dense). We
  only have the word, and CTC must find out by itself which frames show which letter.
  With ~1,000 training clips that is much harder.
- **Unknown model details:** layer sizes, input features and training settings were
  not published.
- **Test set:** we dropped segments with digits from every split (our standard test has
  202 clips, the official one 204).
- **Signer-independent split:** ours is leave-one-signer-out over our own signer
  labels (S1, S2, S3; S4 always in training), averaged over 3 folds. How the paper
  defines its signer-independent split is not known to us.

## 6. What the gap between signers will tell us (once the folds are done)
- **Gap = signer-independent CER − standard CER.** In the standard split, test signers
  were also seen in training. In the folds they are new. The published model loses
  9.2 points (5.1 % → 14.3 %, almost 3× the errors), so a model trained on 2-3
  interpreters already struggles with a new one. Our real-world volunteers will be even
  more different.
- **Per fold:** each fold tests one interpreter. The folds also differ in training data
  (testing on S1 leaves 693 training clips; testing on S2 leaves 923). So a hard fold can
  mean "this signer is unusual" or "less training data"; we will look at both.
- Phase 2 hint (not a result of this phase): MediaPipe loses a hand in 8.1 % of S1's
  frames against 3.9 % for S2 (`results/keypoints/per_signer.csv`). If S1's fold is the
  worst, missing hands may be part of the reason. That is what our two-hand model
  (Phase 5) should help with.

## 7. Open decisions for the authors
1. Run the 12 MLP-BiLSTM runs on Colab/Kaggle (recommended), or on the laptop
   (about 7-23 h)?
2. Approve full HandReader-KP training (12 runs × 100 epochs, GPU only)?
3. The MLP-BiLSTM sizes are our guess. Keep them, or wait for the ICPR paper / ask the
   authors (kirandevraj.r@research.iiit.ac.in is listed on the project page)?
