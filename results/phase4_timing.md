# Phase 4: training time on the laptop CPU (measured 2026-12-15)

Laptop: Intel i5-13420H (4 performance + 4 efficiency cores, 12 threads), no GPU,
PyTorch 2.15.0+cpu. All times are wall-clock seconds per training epoch
(train pass + greedy validation), standard split (994 training clips, batch 32).

## MLP-BiLSTM (configs/baseline_mlp.yaml, 1.71 M parameters)
Command: `python -m src.train --config configs/baseline_mlp.yaml --split standard --seed 0 --time-epochs 2 --threads N`

| torch threads | epoch 1 | epoch 2 |
|---|---|---|
| 8 | 157.6 s | 157.1 s |
| 4 | 83.4 s | 82.0 s |
| 2 | 74.9 s | 74.5 s |

- More threads do not help (8 threads is slower: the efficiency cores slow the others
  down). The LSTM processes frames one after the other, and the backward pass takes
  ~80% of the time (profiled: 0.43 s forward + 2.06 s backward per batch of 32).
- The real run (`results/runs/baseline_mlp/standard/seed0/log.csv`, 4 threads) shows
  82 s per epoch alone, and ~210 s per epoch while a second training job used the CPU,
  so running two jobs at once does not save time.

## HandReader-KP (configs/handreader_kp.yaml, 9.10 M parameters, batch 4)
1-epoch check: `results/runs/handreader_kp_1epoch/standard/seed0/` (log.csv, metrics.json).
- Epoch 1: **673.9 s** (with the MLP-BiLSTM run using the CPU at the same time, 4 threads each).
- Test (greedy + beam search, 202 clips, batch 1): 96.7 s.

## Estimates for all runs (4 splits x 3 seeds = 12 runs per model)
Epoch times of the signer folds are scaled by their training-set size
(fold1 693, fold2 923, fold3 718 clips vs 994 for standard) - an estimate, not measured.

- **MLP-BiLSTM:** one epoch over all 12 runs = 3 x (82 + 57 + 76 + 59) s ~ 13.7 min.
  Early stopping lets a run end between epoch 30 (minimum) and 150 (maximum). How many
  epochs it really needs is not known before the first run finishes:
  30 epochs -> ~7 h, 60 -> ~14 h, 100 -> ~23 h (sequential, laptop CPU).
- **HandReader-KP:** fixed 100 epochs per run (as in their config). With ~674 s per
  epoch: ~19 h per run, ~225 h for 12 runs. Even if the epoch takes half as long with
  the CPU to itself (not measured), it is > 100 h.

Both are far above 2 hours -> use a GPU (notebooks/train_colab.ipynb).
