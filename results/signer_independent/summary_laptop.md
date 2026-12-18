# Signer-independent evaluation, ISL-FS only (seed 0, runs: laptop)

CER (exact words / test clips). Test decoding: greedy, beam 10, beam 10 + spelling LM (alpha 0.7, beta 2.0, tuned on STANDARD validation; the LM of each split uses only that split's train texts + iSign labels + public names).

## base (word CTC)

| Split | Test signer | Train clips | Best / run epochs (stopped by) | Greedy | Beam | Beam + LM |
|---|---|---|---|---|---|---|
| fold3 (= official_signer) | signer_02 | 712 | 69 / 75 (time budget) | 0.0935 (190/496) | 0.0904 (194/496) | 0.0732 (257/496) |
| standard (same signers in train/test) | all 3 | 994 | 84 / 104 (early stopping) | 0.0332 (147/202) | 0.0332 (146/202) | 0.0306 (148/202) |

± = std over the 3 folds (1 seed each), not over seeds.

## Published ISL-FS-Dense keypoint MLP-BiLSTM (ISL-FS project page; not our run)

standard 5.1%, official signer split 14.3% CER. Compare with our fold 3 (= official_signer). Differences: they trained with frame-level letter labels + word labels (our 'frame loss' variant is the closest), RTMPose keypoints (we use MediaPipe), unknown layer sizes and decoding; we drop 2 digit clips (496 vs 498 test clips) and collapse double spaces in the reference text.
