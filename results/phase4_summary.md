# Phase 4 summary: baselines (status 2026-12-15, updated in the evening)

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
- **Layer sizes are our own choice.** We checked the authors' public repository
  github.com/Kirandevraj/ISL-Fingerspelling-Dense (commit ff63d38, 2026-08-16). It holds
  inference code for their **RGB** model only (ResNet-18 + 2-layer BiLSTM with 256 units per
  direction, dropout 0.3, CTC + frame cross-entropy). Its README says the keypoint
  (MLP-BiLSTM) variants "need an RTMPose extraction step and are not included", and
  "Training code is not part of this release". So no MLP sizes, learning rate or epoch
  count are public, and we keep ours. (Decision: public resources only, no email.)
  Two details from that repo matter when we compare numbers: their signer-independent
  test set is `signer_split.csv` (498 clips, = our `official_signer` split), and training
  capped clips at 200 frames (longer clips were subsampled).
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
- 40 unit tests pass (`python -m pytest tests -q`). They include the leak check on all 5
  splits, a deliberately leaked split that must fail, a check that `data/realworld`
  is refused, and the optional frame-level letter labels.
- Resume after an interruption was tested: a run stopped after epoch 1 continued at
  epoch 2.
- **HandReader 1-epoch check (standard split):** it trains, saves checkpoints and tests
  end to end. After 1 epoch it still outputs only blanks (greedy CER 1.0, beam CER 0.903).
  That is normal for a CTC model this early, not a result
  (`results/runs/handreader_kp_1epoch/standard/seed0/metrics.json`).

## 3. Time (details: `results/phase4_timing.md`, `results/speed/profile_mlp_bilstm.md`)
**Where one MLP-BiLSTM epoch spends its time** (laptop CPU, standard split, nothing else
running; `python -m src.profile_epoch --config configs/baseline_mlp.yaml --threads 1 2 3 4 6 8`):

| torch threads | data loading | training (forward + backward + update) | validation (model + greedy) | **seconds per epoch** |
|---|---|---|---|---|
| 1 | 0.9 s | 92.5 s | 0.9 s | 94.4 |
| **2** | 1.1 s | 71.5 s | 0.7 s | **73.3** |
| 3 | 1.6 s | 80.8 s | 0.9 s | 83.2 |
| 4 (used until now) | 2.0 s | 79.6 s | 0.7 s | 82.2 |
| 6 | 2.2 s | 106.7 s | 1.1 s | 110.0 |
| 8 (= physical cores) | 2.4 s | 151.0 s | 1.1 s | 154.6 |

- About **98 % of the time is the training step itself**. Data loading (with augmentation)
  is 1-2 %, validation under 1.5 %.
- Validation already used **greedy decoding only**; beam search runs only once, on the test
  set at the end. (Beam search on the validation set would cost about 8.5 s per epoch.)
- **Threads:** the default is now one thread per physical core (`torch.set_num_threads`,
  `src/utils/cpu.py`), as asked. But on this laptop that is the **slowest** setting: the
  i5-13420H mixes 4 fast and 4 slow cores, and this small LSTM does many tiny matrix
  operations, where threads mostly wait for each other. 2 threads is fastest. So laptop
  runs use `--threads 2`: **73.3 s per epoch, 11 % faster than before (82.2 s with 4
  threads)**. On Kaggle/Colab the default applies (it matters little on a GPU).
- HandReader-KP: about 674 s per epoch on the laptop (measured earlier while another run
  shared the CPU). GPU only.
- **GPU:** `notebooks/train_kaggle.ipynb` (guide in section 8) or `notebooks/train_colab.ipynb`.
  The GPU time per epoch is not measured yet (no GPU here); the first Kaggle log will show it.
- Running on the laptop: MLP-BiLSTM, standard split, seed 0, with the updated transcripts
  and `--threads 2` (`configs/baseline_mlp_laptop.yaml`, log `logs/baseline_mlp_laptop.log`,
  results in `results/runs/baseline_mlp_laptop/`, kept apart from the GPU runs). It shows
  how many epochs a run really needs, and checks that CPU and GPU give similar results.

## 4. Baseline results
`results/baselines.csv` is written by `python -m src.aggregate_results ...` once runs
finish.

| Model | Standard CER (greedy / beam) | official_signer (= fold 3) CER (greedy / beam) | Signer folds, mean of 3 (greedy / beam) |
|---|---|---|---|
| MLP-BiLSTM (ours, word CTC only), 3 seeds | pending | pending | pending |
| HandReader-KP, 1 seed for now | pending | pending | not planned yet |
| *Published* MLP-BiLSTM, ISL-FS-Dense (frame + word labels) | *5.1 %* | *14.3 %* (see note) | – |

Note: the published signer-independent number should be compared with our
`official_signer` column: it is the same split (`signer_split.csv`, 498 test clips; we drop
2 digit clips). With the official signer ids, our fold 3 (test signer_02) has exactly the
same train / val / test segments, so it is trained once and reported under both names. The
mean over the 3 folds is a second, wider check (each of the 3 interpreters is left out once).
**Transcripts:** since 2026-12-15 all runs use the authors' updated transcripts (see
`results/official_dataset/summary.md`). The partial laptop run from the morning used the
old ones; it was moved to `logs/old_partial_run_oldtext/` and is not used.

The published numbers come from the ISL-FS project page
(https://kirandevraj.github.io/ISL-Fingerspelling/, table "MLP-BiLSTM | Keypoint |
Frame + Word"). They are not from our runs.

## 5. How to compare with the published numbers (to fill in when results exist)
Our numbers will probably be **worse**, and not fully comparable:
- **Supervision:** they also trained with frame-level letter labels (ISL-FS-Dense). We
  only have the word, and CTC must find out by itself which frames show which letter.
  With ~1,000 training clips that is much harder.
  (The frame labels are now on disk and can be loaded with `data.letter_labels: true`,
  but no model uses them yet.)
- **Unknown model details:** layer sizes, input features (they used RTMPose, we use
  MediaPipe) and training settings are not public (checked their GitHub repo).
- **Test set:** we dropped segments with digits from every split (our standard test has
  202 clips, the official one 204; official_signer 496 instead of 498).
- **Reference text:** both use the updated transcripts. Their evaluation keeps spaces
  exactly as annotated; we collapse double spaces (our cleaning rule). Small effect.
- **Signer-independent split:** the paper's split = our `official_signer` = fold 3. Folds 1
  and 2 (test signer_00, signer_01) are extra.

## 6. What the gap between signers will tell us (once the folds are done)
- **Gap = signer-independent CER − standard CER.** In the standard split, test signers
  were also seen in training. In the folds they are new. The published model loses
  9.2 points (5.1 % → 14.3 %, almost 3× the errors), so a model trained on 2-3
  interpreters already struggles with a new one. Our real-world volunteers will be even
  more different.
- **Per fold:** each fold tests one interpreter. The folds also differ in training data
  (testing on signer_00 leaves 675 training clips; on signer_01, 910; on signer_02, 712).
  So a hard fold can
  mean "this signer is unusual" or "less training data"; we will look at both.
- Phase 2 hint (not a result of this phase): MediaPipe loses a hand in 8.1 % of
  signer_00's frames against 4.0 % for signer_01 (`results/keypoints/per_signer.csv`).
  If signer_00's fold (fold 1) is the
  worst, missing hands may be part of the reason. That is what our two-hand model
  (Phase 5) should help with.

## 7. Decisions (2026-12-15) and what is still open
Taken: GPU training on Kaggle (or Colab); MLP-BiLSTM on standard + 3 folds × 3 seeds
(12 runs; fold 3 = official_signer); HandReader-KP 1 seed on standard + fold 3; our MLP
sizes stay (nothing public); public resources only; updated transcripts from now on;
official signer ids for everything (2026-12-15, evening; our clustering labels are kept
in `data/splits/signer_labels_clustering.csv` only for the record).

**Signer labels:** Face clustering agreed with the official labels on 99.3% of segments
(1,288 / 1,297 used segments). The 9 disagreeing segments (3 source videos): 7 in the
clustering group "S4" (officially signer_00; there is no 4th signer) and 2 in video
jm3Yzwi_Csw (clustering S2, officially signer_02). List:
`results/official_dataset/summary.md`, section 2.

Open:
1. Use the frame-level letter labels as an extra training loss (like ISL-FS-Dense)? Only
   for our own model (Phase 5), or also for the baseline?
2. HandReader-KP: more seeds and folds 1-2, after the first 2 runs?

## 8. Step by step: training on Kaggle
You need a Kaggle account with a **verified phone number** (Kaggle only gives GPUs to
verified accounts: kaggle.com → your picture → Settings → Phone verification).

**A. On the laptop (once per code change)**
1. Open a terminal and type:
   ```bash
   cd ~/Desktop/isl-fingerspelling
   source .venv/bin/activate
   bash scripts/pack_for_colab.sh
   ```
2. It makes 3 files in the folder `colab_upload/`: `isl.bundle` (the code),
   `isl_fs_data.tgz` (keypoints + labels, no videos) and `handreader.tgz` (HandReader code).
   If it prints "WARNING: uncommitted changes", commit first and run it again.

**B. Upload the 3 files as a PRIVATE Kaggle dataset (once)**
3. On kaggle.com click **Datasets** (left menu) → **+ New Dataset**.
4. Drag the 3 files from `colab_upload/` into the window. Title: e.g. `isl-fs-private`.
5. Check that it says **Private** (ISL-FS is CC BY-NC: never make it public). Click **Create**
   and wait until the upload is finished. (If Kaggle unpacks the `.tgz` files by itself,
   that is fine: the notebook handles both.)
   After a code change: open the dataset → **New Version** → upload the 3 new files.

**C. Make the notebook (once)**
6. Click **Code** (left menu) → **+ New Notebook**.
7. In the notebook: **File → Import Notebook** → choose `notebooks/train_kaggle.ipynb` from
   the laptop.
8. In the right panel, **Input → + Add Input** → **Datasets** → **Your Work** → click the
   **+** next to `isl-fs-private`.
9. In the right panel, **Session options → Accelerator → GPU T4 x2** (choose T4: newer
   PyTorch versions no longer support the older P100). Internet can stay off.

**D. Quick check (5 minutes)**
10. Click into the first code cell and press **Shift+Enter** five times (cells 1 to 5).
    Check: cell 3 prints `1308`; cell 5 prints a GPU name (not "NONE") and
    `40 passed` (or more). If something fails, copy the red error message to Claude.
11. Do not run the training cells here: a normal session stops when you close the browser.

**E. The real run (runs in the background, the browser can be closed)**
12. Top right: **Save Version** → choose **Save & Run All (Commit)** → **Save**.
13. It trains for up to 11 hours, then stops by itself between two epochs (Kaggle's limit
    is 12 hours). Progress: **Code → Your Work** → the notebook → the running version → **Logs**.

**F. Get the results**
14. When the version is finished, open it → **Output** tab → download
    `results_for_laptop.zip`.
15. On the laptop:
    ```bash
    cd ~/Desktop/isl-fingerspelling
    unzip -o ~/Downloads/results_for_laptop.zip -d .
    grep -c "" results/baselines.csv     # the table is there
    ```
    Then tell Claude, who checks the numbers and fills in section 4.

**G. If not all runs finished (the last lines of the log say "time limit")**
16. Open the notebook again (**Edit**). **+ Add Input** → **Notebooks** → **Your Work** →
    add **this same notebook** (its output holds the checkpoints).
17. **Save Version → Save & Run All** again. The notebook copies the old checkpoints back:
    finished runs are skipped, the unfinished one continues from its last epoch.
    Repeat until the log says all runs are done. Kaggle has a weekly GPU time limit
    (shown in your Kaggle settings); the work is never lost, it just continues next time.
