"""Step 2: find the interpreter's face in every sampled frame and embed it.

Tool: insightface, model pack "buffalo_s" (SCRFD face detector + ArcFace
MobileFaceNet recogniser), run on CPU with onnxruntime. The pretrained models are
licensed for non-commercial research only (fine for this project).

A face EMBEDDING is a list of 512 numbers describing a face. Two photos of the same
person give embeddings that point in almost the same direction (high cosine
similarity); different people point in different directions.

Per frame:  if several faces are found, keep the LARGEST one (the interpreter fills
            most of the picture). Frames with no face are recorded.
Per segment: embedding = mean of its valid frame embeddings, then L2-normalised
             (rescaled to length 1 so cosine distances are comparable).

Outputs (local only, ignored by git):
    data/cache/signer_faces/embeddings.npz   per-frame and per-segment embeddings
    data/cache/signer_faces/crops/{uid}_{k}.jpg   112 px face crops (for checking)

Usage (from the repo root):
    python -m src.signers.embed_faces              # uses 2 CPU threads
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pandas as pd
from tqdm import tqdm

from src.signers.sample_frames import POSITIONS, RAW_DIR, frame_path

OUT_DIR = Path("data/cache/signer_faces")
EMB_FILE = OUT_DIR / "embeddings.npz"
CROP_DIR = OUT_DIR / "crops"
EMB_DIM = 512


def load_face_model(threads: int):
    """insightface detector + recogniser, limited to `threads` CPU threads."""
    from insightface.app import FaceAnalysis
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads      # threads inside one operation
    options.inter_op_num_threads = 1            # no parallel operations
    app = FaceAnalysis(name="buffalo_s", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"], sess_options=options)
    app.prepare(ctx_id=-1, det_size=(640, 640))  # ctx_id=-1 -> CPU
    return app


def save_crop(img: np.ndarray, bbox: np.ndarray, path: Path) -> None:
    """Save a square 112 px crop around the face box (with a 20% margin)."""
    x1, y1, x2, y2 = bbox
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, 0.6 * max(x2 - x1, y2 - y1)
    h, w = img.shape[:2]
    a, b = int(max(cx - half, 0)), int(max(cy - half, 0))
    c, d = int(min(cx + half, w)), int(min(cy + half, h))
    if c > a and d > b:
        cv2.imwrite(str(path), cv2.resize(img[b:d, a:c], (112, 112)))


def main(threads: int) -> None:
    cv2.setNumThreads(1)
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    app = load_face_model(threads)
    uids = pd.read_csv(RAW_DIR / "fingerspelling_annotations.csv")["uid"].tolist()
    K = len(POSITIONS)

    frame_emb = np.full((len(uids), K, EMB_DIM), np.nan, dtype=np.float32)
    det_score = np.full((len(uids), K), np.nan, dtype=np.float32)
    face_area = np.full((len(uids), K), np.nan, dtype=np.float32)   # fraction of the image
    n_faces = np.zeros((len(uids), K), dtype=np.int16)

    for i, uid in enumerate(tqdm(uids, desc="faces")):
        for k in range(K):
            img = cv2.imread(str(frame_path(uid, k)))
            if img is None:
                continue
            faces = app.get(img)
            n_faces[i, k] = len(faces)
            if not faces:
                continue                                    # no face: stays NaN
            area = lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
            face = max(faces, key=area)                     # largest face = interpreter
            frame_emb[i, k] = face.normed_embedding
            det_score[i, k] = face.det_score
            face_area[i, k] = area(face) / (img.shape[0] * img.shape[1])
            save_crop(img, face.bbox, CROP_DIR / f"{uid}_{k}.jpg")

    # Segment embedding: mean of valid frames, then rescale to length 1
    valid = ~np.isnan(frame_emb[..., 0])                    # (N, K)
    seg_emb = np.full((len(uids), EMB_DIM), np.nan, dtype=np.float32)
    for i in range(len(uids)):
        if valid[i].any():
            m = frame_emb[i, valid[i]].mean(axis=0)
            seg_emb[i] = m / np.linalg.norm(m)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(EMB_FILE, uid=np.array(uids), frame_emb=frame_emb, seg_emb=seg_emb,
             det_score=det_score, face_area=face_area, n_faces=n_faces)

    print(f"frames: {valid.size}, face found: {valid.sum()}, no face: {(~valid).sum()}")
    print(f"frames with more than one face: {(n_faces > 1).sum()}")
    print(f"segments with no face in any frame: {(~valid.any(axis=1)).sum()}, "
          f"with a face in only 1 of 3 frames: {(valid.sum(axis=1) == 1).sum()}")
    print(f"saved {EMB_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=2)
    main(parser.parse_args().threads)
