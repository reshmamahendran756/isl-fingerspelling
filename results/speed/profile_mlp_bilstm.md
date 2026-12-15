# One-epoch profile: mlp_bilstm (standard split, cpu)

Written by `python -m src.profile_epoch --config configs/baseline_mlp.yaml --threads 1 2 3 4 6 8`. Physical cores: 8.

| threads | data loading | training (fwd+bwd+step) | val: model | val: greedy decode | epoch as trained | val: beam decode (not done per epoch) |
|---|---|---|---|---|---|---|
| 1 | 0.94 s | 92.54 s | 0.87 s | 0.0 s | **94.4 s** | 8.55 s |
| 2 | 1.12 s | 71.53 s | 0.68 s | 0.0 s | **73.3 s** | 8.57 s |
| 3 | 1.58 s | 80.77 s | 0.85 s | 0.0 s | **83.2 s** | 8.32 s |
| 4 | 1.95 s | 79.56 s | 0.69 s | 0.0 s | **82.2 s** | 8.31 s |
| 6 | 2.19 s | 106.69 s | 1.1 s | 0.0 s | **110.0 s** | 8.28 s |
| 8 | 2.41 s | 151.02 s | 1.08 s | 0.0 s | **154.6 s** | 8.24 s |
