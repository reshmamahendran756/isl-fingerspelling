"""Step 1: save 3 frames per SEGMENT (at 20%, 50% and 80% of its duration).

We sample per segment, not per source video, so that an interpreter change inside
one YouTube video is still caught.

Output (local only, ignored by git):
    data/cache/signer_frames/{uid}_{k}.jpg     k = 0, 1, 2  (20%, 50%, 80%)
Frames are resized to 480 px high: enough for face detection, and ~4x less disk.

Usage (from the repo root):
    python -m src.signers.sample_frames
Re-running skips frames that already exist.
"""
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

RAW_DIR = Path("data/raw/isl_fs")
FRAME_DIR = Path("data/cache/signer_frames")
POSITIONS = (0.2, 0.5, 0.8)
HEIGHT = 480


def frame_path(uid: str, k: int) -> Path:
    """Where frame k of segment uid is stored."""
    return FRAME_DIR / f"{uid}_{k}.jpg"


def sample_segment(uid: str) -> int:
    """Save the 3 frames of one segment. Returns how many frames could not be read."""
    targets = [k for k in range(len(POSITIONS)) if not frame_path(uid, k).exists()]
    if not targets:
        return 0
    cap = cv2.VideoCapture(str(RAW_DIR / "videos" / f"{uid}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    failed = 0
    for k in targets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(POSITIONS[k] * (n - 1)))
        ok, frame = cap.read()
        if not ok:
            failed += 1
            continue
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (round(w * HEIGHT / h), HEIGHT), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(frame_path(uid, k)), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cap.release()
    return failed


def main() -> None:
    cv2.setNumThreads(1)                       # stay light: keypoint extraction is running
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    uids = pd.read_csv(RAW_DIR / "fingerspelling_annotations.csv")["uid"]
    failed = sum(sample_segment(u) for u in tqdm(uids, desc="sampling frames"))
    n_files = len(list(FRAME_DIR.glob("*.jpg")))
    print(f"{n_files} frame files in {FRAME_DIR} (expected {3 * len(uids)}); unreadable frames: {failed}")


if __name__ == "__main__":
    main()
