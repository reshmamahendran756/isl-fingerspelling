# Demo set-up comparison on ISL-FS VALIDATION (tools/choose_demo_setup.py)

Beam width 10. LM = best point of the grid (variant all, alpha 0.3/0.5/0.7/1.0, beta 1/2/3) for that model + TTA.

| Model | TTA | LM | CER greedy | CER beam | Exact (beam) |
|---|---|---|---|---|---|
| epoch84 | none | no | 0.0396 | 0.0405 | 69/101 |
| epoch84 | none | all a=0.7 b=2.0 | 0.0396 | 0.0315 | 75/101 |
| epoch84 | tta_logprob | no | 0.0432 | 0.0396 | 68/101 |
| epoch84 | tta_logprob | all a=0.5 b=3.0 | 0.0432 | 0.0342 | 74/101 |
| epoch84 | tta_prob | no | 0.0405 | 0.0378 | 70/101 |
| epoch84 | tta_prob | all a=0.5 b=2.0 | 0.0405 | 0.0333 | 74/101 |
| finetune_isign | none | no | 0.0351 | 0.0342 | 73/101 |
| finetune_isign **(chosen)** | none | all a=0.3 b=2.0 | 0.0351 | 0.0270 | 78/101 |
| finetune_isign | tta_logprob | no | 0.0396 | 0.0351 | 72/101 |
| finetune_isign | tta_logprob | all a=0.3 b=2.0 | 0.0396 | 0.0288 | 77/101 |
| finetune_isign | tta_prob | no | 0.0387 | 0.0342 | 73/101 |
| finetune_isign | tta_prob | all a=0.3 b=2.0 | 0.0387 | 0.0288 | 76/101 |
