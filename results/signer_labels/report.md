# Automatic signer labels for ISL-FS (face clustering)

> **Correction (2026-12-15): ISL-FS has 3 signers, not 4.** The official signer ids
> (`signer_split.csv` in HF `kirandevraj/ISL-Fingerspelling`) show that the small cluster 4
> ("S4", 7 segments) is signer_00, the same person as S1. Since then every split uses the
> official ids (`data/splits/signer_labels.csv`); the clustering labels below are kept for
> the record in `data/splits/signer_labels_clustering.csv` and are not used.
> Face clustering agreed with the official labels on 99.3% of segments (1,288 of the
> 1,297 segments we use; the 9 others: the 7 "S4" segments and 2 segments of video
> jm3Yzwi_Csw, which is signer_02 officially and S2 in the clustering). Details:
> `results/official_dataset/summary.md`.

**Status (2026-12-14, before the correction):** the authors checked every cluster and all 66
flagged segments in `tools/label_signers.py` by eye. Those 1,293 rows keep
`label_source = auto` (only the 15 labels set by clicking are `manual`).

**For the paper:** Face clustering agreed with the official labels on 99.3% of segments.

All numbers come from `clustering.json` and `per_signer.csv` in this folder.

## Why
The released ISL-FS has no signer ids, but our leave-one-signer-out experiments need
them. Instead of labelling 1,308 segments by hand, we grouped them by the interpreter's
face and then check the groups by eye.

## Method (in simple words)
1. **Frames.** From every segment (not every video) we took 3 frames, at 20%, 50% and
   80% of its length, to catch interpreter changes even inside a video
   (`src/signers/sample_frames.py`).
2. **Faces.** We found the face in each frame with insightface (model pack `buffalo_s`:
   SCRFD detector + ArcFace recogniser, CPU) and turned it into an *embedding*: 512
   numbers that are similar for photos of the same person. If a frame had several faces we
   kept the largest. A segment's embedding is the mean of its frames
   (`src/signers/embed_faces.py`).
   - A face was found in **all 3,924 frames**.
   - 46 frames had a second "face"; we checked some by eye: they were false detections
     (a hand, a drawing in a purple studio background), always much smaller than the real
     face (median 18% of its area), so "keep the largest" picked the interpreter.
3. **Clustering** (`src/signers/cluster_faces.py`). Agglomerative clustering with cosine
   distance and a distance threshold of 0.6 (the number of groups is *not* fixed in
   advance), compared with HDBSCAN.
4. **Flags** for segments that need a human look (see below).

## Results
- **4 clusters** (sizes 537 / 496 / 268 / 7). Silhouette score **0.77** (scale -1 to 1;
  higher = better separated).
- **Stable:** any threshold from 0.4 to 0.7 gives the same 4 clusters. The last joins
  happen at distances 0.29-0.31 (inside a person) and then jump to 0.73, 0.86, 0.95
  (between people): a clear gap.
- **HDBSCAN agrees:** 3 clusters (268 / 537 / 501) + 2 "noise" segments; agreement with
  agglomerative clustering (adjusted Rand index) **0.994**. Clusters 1, 2 and 3 are
  identical in both methods. The only difference is the small cluster 4: HDBSCAN puts 5 of
  its 7 segments into cluster 2 and calls the other 2 noise. HDBSCAN needs at least 10
  segments to form a cluster (`min_cluster_size=10`), so it cannot keep a 7-segment group
  apart.
- **Our 15 manual labels agree 100%** with the clusters (S1 -> cluster 1, S2 -> cluster 3,
  S3 -> cluster 2). The clusters were named after them.
- **Cluster 4 (7 segments, 2 complete source videos) was a clustering error.** Its
  embedding is far from every other cluster (0.68-0.89 from the other centres), and the
  videos look different (no "ISH NEWS" logo, other studio), so we first took it for a new
  person. The official ids show it is signer_00 (= S1). Lesson: a different studio and look
  can move one person's face embedding far enough to form its own cluster.

| Signer | Cluster | Segments | Source videos | Minutes | Official train | Official test |
|---|---|---|---|---|---|---|
| S1 | 1 | 537 | 185 | 30.05 | 443 | 94 |
| S3 | 2 | 496 | 198 | 27.87 | 427 | 69 |
| S2 | 3 | 268 | 114 | 12.60 | 230 | 38 |
| "S4" (= signer_00, see correction) | 4 | 7 | 2 | 0.33 | 4 | 3 |
| total | | 1,308 | 499 | 70.85 | 1,104 | 204 |

## Flags (segments to check by hand)
| Reason | Segments |
|---|---|
| no face in 2 or more of 3 frames | 0 |
| the 3 frames fall in different clusters | 0 |
| far from its cluster centre (top 5%, distance > 0.153) | 66 (51 in S1, 15 in S3) |
| same source video split over clusters | 0 |
| **any flag** | **66** |

No interpreter change was found inside any segment or any source video.
"Far from centre" always flags 5% of segments by design; most S1 flags are unusual looks
(hair down, other studio), which is why they need a human look, not because they are wrong.

## Self-check (contact sheet)
`audit_sheet.jpg` (local only, contains faces): 30 random auto-labelled segments, 3 frames
+ face crop each, grouped by cluster. Looked at by eye: every row in a cluster shows the
same person, across many outfits and two studio backgrounds; within every segment the
three frames show one person. One flagged S1 segment (hair down, different make-up) looks
like the same person but is the kind of case to confirm.

## Decisions taken
- (2026-12-15, replaces the earlier S4 decision) Official signer ids for everything;
  the folds test on signer_00, signer_01 and signer_02.
- The signer sizes are unbalanced (S2 has about half the data of S1 or S3), so fold
  results are reported per fold as well as the mean.
