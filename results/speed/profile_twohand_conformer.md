# One-epoch profile: twohand_conformer (standard split, cpu)

Written by `python -m src.profile_epoch --config configs/twohand_conformer.yaml --threads 2 8`. Physical cores: 8.

| threads | data loading | training (fwd+bwd+step) | val: model | val: greedy decode | epoch as trained | val: beam decode (not done per epoch) |
|---|---|---|---|---|---|---|
| 2 | 2.25 s | 91.54 s | 1.85 s | 0.0 s | **95.8 s** | 8.1 s |
| 8 | 3.84 s | 134.11 s | 2.13 s | 0.0 s | **140.3 s** | 8.28 s |
