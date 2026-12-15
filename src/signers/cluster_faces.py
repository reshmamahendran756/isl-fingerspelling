"""Steps 3 + 4: cluster the segment face embeddings and flag uncertain segments.

Clustering (cosine distance = 1 - cosine similarity; 0 = same direction):
  * Agglomerative clustering, average linkage, with a DISTANCE THRESHOLD: start
    with every segment alone, keep joining the two closest groups, stop when the
    next join would be further apart than the threshold. The number of clusters is
    NOT fixed in advance. We also print how many clusters other thresholds give,
    so you can see whether the result is stable.
  * HDBSCAN (for comparison): finds dense groups; points that fit nowhere get
    label -1 ("noise").
  * Silhouette score (-1..1): how much closer a segment is to its own cluster than
    to the next one. Higher = better separated.

Flags (a segment can have several, joined with ";"):
  few_faces      no face in 2 or more of its 3 frames
  frames_split   its 3 frames are closest to different cluster centres
  far_from_centre in the top 5% of distance to its own cluster centre
  video_split    segments of the same source video fall in different clusters

Writes data/splits/signer_labels_clustering.csv with columns
  uid, video_id, signer, label_source, cluster_id, flagged_reason
Rows with label_source == "manual" are NEVER changed (signer and source kept;
only cluster_id / flagged_reason are filled in for information).
Auto rows get the cluster's name: if manual labels exist inside a cluster and all
agree, the cluster is named after them (e.g. "S1"); otherwise "C<id>".

Also writes results/signer_labels/clustering.md and clustering.json.

Usage (from the repo root):
    python -m src.signers.cluster_faces                 # default threshold
    python -m src.signers.cluster_faces --threshold 0.6
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import HDBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.signers.embed_faces import EMB_FILE

LABELS = Path("data/splits/signer_labels_clustering.csv")
OUT_DIR = Path("results/signer_labels")
FAR_PERCENTILE = 95          # top 5% distance to centre -> flagged
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def centroids(emb: np.ndarray, labels: np.ndarray) -> dict:
    """Mean embedding of each cluster, rescaled to length 1."""
    out = {}
    for c in sorted(set(labels)):
        if c < 0:
            continue
        m = emb[labels == c].mean(axis=0)
        out[c] = m / np.linalg.norm(m)
    return out


def agglomerative(emb: np.ndarray, threshold: float) -> np.ndarray:
    """Cluster ids 1..K, numbered by size (1 = biggest)."""
    raw = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=threshold).fit_predict(emb)
    order = [c for c, _ in Counter(raw).most_common()]
    return np.array([order.index(c) + 1 for c in raw])


def load_existing_labels() -> pd.DataFrame | None:
    """Read the current labels file, converting the old format if needed."""
    if not LABELS.exists():
        return None
    df = pd.read_csv(LABELS)
    if "label_source" not in df.columns:        # old tool format: every row was by hand
        df["label_source"] = "manual"
    return df


def flag_segments(uids, video_ids, emb, frame_emb, labels, cents) -> list[str]:
    """Return the flagged_reason string for every segment ('' = not flagged)."""
    n = len(uids)
    reasons = [[] for _ in range(n)]
    ids = sorted(cents)
    C = np.stack([cents[c] for c in ids])                       # (K, 512)

    valid = ~np.isnan(frame_emb[..., 0])                        # (N, 3)
    dist_to_centre = np.array([1 - emb[i] @ cents[labels[i]] for i in range(n)])
    far_cut = np.percentile(dist_to_centre, FAR_PERCENTILE)

    video_clusters = pd.Series(labels).groupby(pd.Series(video_ids)).nunique()
    for i in range(n):
        if (~valid[i]).sum() >= 2:
            reasons[i].append("few_faces")
        frame_ids = [ids[int(np.argmax(C @ frame_emb[i, k]))] for k in range(3) if valid[i, k]]
        if len(set(frame_ids)) > 1:
            reasons[i].append("frames_split")
        if dist_to_centre[i] > far_cut:
            reasons[i].append("far_from_centre")
        if video_clusters[video_ids[i]] > 1:
            reasons[i].append("video_split")
    return [";".join(r) for r in reasons], dist_to_centre, far_cut


def main(threshold: float) -> None:
    d = np.load(EMB_FILE)
    uids, emb, frame_emb = d["uid"].astype(str), d["seg_emb"], d["frame_emb"]
    video_ids = np.array([u[:11] for u in uids])
    assert not np.isnan(emb).any(), "some segments have no face embedding at all"
    dist = squareform(pdist(emb, metric="cosine"))
    np.fill_diagonal(dist, 0.0)                 # rounding leaves ~1e-7 on the diagonal
    dist = np.clip(dist, 0.0, None)

    # --- how stable is the number of clusters across thresholds?
    sweep = {t: len(set(agglomerative(emb, t))) for t in THRESHOLDS}
    heights = linkage(emb, method="average", metric="cosine")[:, 2]
    last_merges = sorted(heights)[-6:]                          # distances of the final joins

    # --- main result
    labels = agglomerative(emb, threshold)
    sizes = Counter(labels)
    sil = silhouette_score(emb, labels, metric="cosine") if len(sizes) > 1 else float("nan")

    # --- HDBSCAN for comparison (precomputed cosine distances)
    hdb = HDBSCAN(min_cluster_size=10, metric="precomputed", copy=True).fit_predict(dist)
    hdb_sizes = Counter(hdb)
    core = hdb >= 0
    hdb_sil = (silhouette_score(dist[np.ix_(core, core)], hdb[core], metric="precomputed")
               if len(set(hdb[core])) > 1 else float("nan"))
    ari = adjusted_rand_score(labels[core], hdb[core]) if core.any() else float("nan")

    # --- flags
    cents = centroids(emb, labels)
    flagged, dist_to_centre, far_cut = flag_segments(uids, video_ids, emb, frame_emb, labels, cents)

    # --- names for clusters, using manual labels where they agree
    old = load_existing_labels()
    manual = {} if old is None else {
        r.uid: r.signer for r in old.itertuples() if r.label_source == "manual"}
    cluster_name, manual_check = {}, {}
    for c in sorted(sizes):
        names = Counter(manual[u] for u in uids[labels == c] if u in manual)
        manual_check[int(c)] = dict(names)
        real = {k: v for k, v in names.items() if k not in ("unsure", "unclear")}
        cluster_name[c] = next(iter(real)) if len(real) == 1 else f"C{c}"

    rows = []
    for i, u in enumerate(uids):
        is_manual = u in manual
        rows.append({"uid": u, "video_id": video_ids[i],
                     "signer": manual[u] if is_manual else cluster_name[labels[i]],
                     "label_source": "manual" if is_manual else "auto",
                     "cluster_id": int(labels[i]), "flagged_reason": flagged[i]})
    out = pd.DataFrame(rows)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(LABELS, index=False)

    # --- report numbers
    reason_counts = Counter(r for f in flagged for r in f.split(";") if r)
    n_frames_multi = int((d["n_faces"] > 1).sum())
    summary = {
        "threshold": threshold, "n_segments": len(uids),
        "agglomerative": {"n_clusters": len(sizes), "sizes": {int(k): int(v) for k, v in sizes.items()},
                          "silhouette": round(float(sil), 4)},
        "threshold_sweep": {str(k): v for k, v in sweep.items()},
        "last_merge_distances": [round(float(h), 4) for h in last_merges],
        "hdbscan": {"n_clusters": len([k for k in hdb_sizes if k >= 0]),
                    "sizes": {int(k): int(v) for k, v in sorted(hdb_sizes.items())},
                    "noise": int(hdb_sizes.get(-1, 0)),
                    "silhouette_without_noise": round(float(hdb_sil), 4),
                    "adjusted_rand_vs_agglomerative": round(float(ari), 4)},
        "flags": {"any": int(sum(1 for f in flagged if f)), **{k: int(v) for k, v in reason_counts.items()}},
        "far_from_centre_cutoff": round(float(far_cut), 4),
        "cluster_names": {int(k): v for k, v in cluster_name.items()},
        "manual_labels_per_cluster": manual_check,
        "frames_with_several_faces": n_frames_multi,
        "max_distance_to_centre_per_cluster": {
            int(c): round(float(dist_to_centre[labels == c].max()), 4) for c in sizes},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "clustering.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"wrote {LABELS} ({(out.label_source == 'manual').sum()} manual rows kept)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="cosine distance at which agglomerative clustering stops joining")
    main(parser.parse_args().threshold)
