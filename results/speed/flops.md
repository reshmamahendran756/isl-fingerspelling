# FLOPs per training epoch (standard split) and a T4 GPU time ESTIMATE

Written by `python -m src.count_flops --configs configs/baseline_mlp.yaml configs/twohand_conformer.yaml`. Compute only (forward + backward on train, forward on validation); data loading and Python overhead are not included. See the docstring of src/count_flops.py.

| model | parameters | TFLOP per epoch | T4 compute time at 30 % of peak | at 10 % of peak |
|---|---|---|---|---|
| mlp_bilstm | 1,712,668 | 1.056 | 0.43 s | 1.3 s |
| twohand_conformer | 2,420,828 | 4.089 | 1.68 s | 5.05 s |
