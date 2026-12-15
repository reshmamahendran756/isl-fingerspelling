"""Step 6: contact sheet of random AUTO-labelled segments, grouped by cluster.

Each row = one segment: its 3 sampled frames (20%, 50%, 80%) + its face crop.
Rows are grouped under a header per cluster, so a person who does not belong to the
group stands out. Used to check the clustering by eye before handing over.

Output: results/signer_labels/audit_sheet.jpg (contains faces: local only, not in git)

Usage (from the repo root):
    python -m src.signers.audit_sheet            # 30 random segments, seed 0
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LABELS = Path("data/splits/signer_labels_clustering.csv")
FRAME_DIR = Path("data/cache/signer_frames")
CROP_DIR = Path("data/cache/signer_faces/crops")
OUT = Path("results/signer_labels/audit_sheet.jpg")
TILE_W, TILE_H = 150, 175


def tile(path: Path, w: int = TILE_W, h: int = TILE_H) -> np.ndarray:
    """Read an image and fit it into a w x h tile (grey if missing)."""
    img = cv2.imread(str(path))
    if img is None:
        return np.full((h, w, 3), 200, np.uint8)
    return cv2.resize(img, (w, h))


def header(text: str, width: int, height: int = 30) -> np.ndarray:
    bar = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return bar


def main(n: int, seed: int, per_row: int = 3) -> None:
    df = pd.read_csv(LABELS, keep_default_na=False)
    sample = df[df["label_source"] == "auto"].sample(n, random_state=seed)
    blocks = []
    for c, group in sample.groupby("cluster_id"):
        strips = []
        for r in group.itertuples():
            imgs = [tile(FRAME_DIR / f"{r.uid}_{k}.jpg") for k in range(3)]
            imgs.append(tile(CROP_DIR / f"{r.uid}_1.jpg", TILE_H, TILE_H))   # face crop
            strip = np.hstack(imgs)
            label = header(f"{r.uid}" + (" FLAG" if r.flagged_reason else ""), strip.shape[1], 22)
            strips.append(np.vstack([label, strip]))
        # arrange the segments of this cluster in rows of `per_row`
        blank = np.full_like(strips[0], 255)
        strips += [blank] * (-len(strips) % per_row)
        grid = np.vstack([np.hstack(strips[i:i + per_row]) for i in range(0, len(strips), per_row)])
        title = f"cluster {c} -> {group['signer'].iloc[0]}  ({len(group)} of the {n} sampled segments)"
        blocks.append(np.vstack([header(title, grid.shape[1], 34), grid]))
    width = max(b.shape[1] for b in blocks)
    blocks = [np.hstack([b, np.full((b.shape[0], width - b.shape[1], 3), 255, np.uint8)]) for b in blocks]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), np.vstack(blocks), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"saved {OUT}: {n} segments, clusters {sample['cluster_id'].value_counts().to_dict()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    main(a.n, a.seed)
