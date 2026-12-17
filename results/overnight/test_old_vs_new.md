# TEST CER: old vs new demo default (ISL-FS standard test, 202 clips)

Settings were fixed on validation before this run (val_comparison.md).

| | Model | TTA | LM | CER greedy | CER beam | Exact (beam) |
|---|---|---|---|---|---|---|
| old default | epoch84 | none | no | 0.0332 | 0.0332 | 146/202 |
| new default | finetune_isign | none | all a=0.3 b=2.0 | 0.0252 | 0.0204 | 162/202 |

Greedy decoding ignores the LM, so greedy only changes with the model / TTA.

For information only (computed AFTER the choice was fixed; not used for any decision):
which part gives the gain (TEST, beam 10).

| Model | LM | CER beam | Source |
|---|---|---|---|
| epoch84 | no | 0.0332 | `results/lm/decoding_D_epoch84_none_test.json` |
| epoch84 | all a=0.7 b=2.0 (its own val choice) | 0.0306 | `results/lm/decoding_info_epoch84_lm_test.json` |
| finetune_isign (epoch 30) | no | 0.0252 | `results/lm/decoding_info_finetune_nolm_test.json` |
| finetune_isign (epoch 30) | all a=0.3 b=2.0 | 0.0204 | `results/lm/decoding_D_finetune_isign_none_test.json` |
