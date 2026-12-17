# Signer framing on ISL-FS validation (tools/eval_framing.py)

Canvas 1280x720 (simulated webcam), signer height = scale x 720 px. Crop only if zoom >= 1.25. Original clips cropped: 1/101.

| Scale | Crop | CER beam | CER greedy | Exact | Clips cropped | Median zoom | Any hand % | Both hands % |
|---|---|---|---|---|---|---|---|---|
| 0.3 | no | 0.0432 | 0.0441 | 68/101 | 0 | 1.0 | 99.9 | 94.7 |
| 0.3 | yes | 0.0396 | 0.0396 | 70/101 | 101 | 6.96 | 99.9 | 93.9 |
| 0.5 | no | 0.0405 | 0.0387 | 69/101 | 0 | 1.0 | 99.9 | 94.8 |
| 0.5 | yes | 0.0369 | 0.0387 | 71/101 | 101 | 4.1 | 99.9 | 94.4 |
| 1.0 | no | 0.0414 | 0.0414 | 70/101 | 0 | 1.0 | 99.9 | 95.1 |
| 1.0 | yes | 0.0423 | 0.0432 | 67/101 | 101 | 2.09 | 99.8 | 94.3 |
