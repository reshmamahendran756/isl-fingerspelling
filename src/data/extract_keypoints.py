"""Extract MediaPipe Holistic keypoints from every video (one .npz per video).

The 54 points we keep per frame (same layout as HandReader):
    index  0-20 : LEFT hand, 21 MediaPipe hand landmarks (0 = wrist, 4 = thumb tip,
                  8 = index tip, 12 = middle tip, 16 = ring tip, 20 = pinky tip)
    index 21-41 : RIGHT hand, same 21 landmarks
    index 42-53 : 12 upper-body pose landmarks = MediaPipe pose indices 11..22:
                  42 = 11 left shoulder   43 = 12 right shoulder
                  44 = 13 left elbow      45 = 14 right elbow
                  46 = 15 left wrist      47 = 16 right wrist
                  48 = 17 left pinky      49 = 18 right pinky
                  50 = 19 left index      51 = 20 right index
                  52 = 21 left thumb      53 = 22 right thumb

Left / right ("handedness"):
    Holistic's `left_hand_landmarks` is the SIGNER'S OWN left hand (anatomical left),
    the same convention as pose point 15 "left wrist". It is NOT "the hand on the
    left side of the image". We store hands by the signer's anatomical side, so
    index 0-20 is always the signer's left hand. `check_handedness()` verifies this on
    real data: the left-hand wrist must lie next to the pose LEFT wrist.
    (Horizontal-mirror augmentation must therefore swap left and right blocks.)

Saved in each .npz:
    kp        (T, 54, 3) float32  x, y in [0, 1] (fraction of image width/height), z depth.
                                  Missing points are NaN, never zero.
    mask      (T, 54)    uint8    1 = detected, 0 = missing
    pose_vis  (T, 12)    float32  MediaPipe visibility score of the 12 pose points (NaN if no pose)
    fps, width, height, uid, text, signer, model_complexity
    (width/height are needed to undo the x/y squashing: x*width, y*height = pixels.)

Usage (from the repo root):
    python -m src.data.extract_keypoints                       # all videos
    python -m src.data.extract_keypoints --limit 20 --workers 6
    python -m src.data.extract_keypoints --model-complexity 1 --out some/dir
Already finished videos are skipped, so the command can be re-run after a crash.
"""
import argparse
import os
import time
import traceback
import multiprocessing
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

RAW_DIR = Path("data/raw/isl_fs")
OUT_DIR = Path("data/keypoints/isl_fs")
FAILED_LOG = Path("results/keypoints/failed.txt")
LABELS = Path("data/splits/signer_labels.csv")

N_HAND = 21
POSE_IDS = list(range(11, 23))            # MediaPipe pose 11..22 (shoulders .. thumbs)
N_POINTS = 2 * N_HAND + len(POSE_IDS)     # 54
LEFT = slice(0, 21)
RIGHT = slice(21, 42)
POSE = slice(42, 54)


def landmarks_to_array(landmarks, ids=None):
    """Convert a MediaPipe landmark list to (N, 3) xyz and (N,) visibility arrays."""
    points = landmarks.landmark if ids is None else [landmarks.landmark[i] for i in ids]
    xyz = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
    vis = np.array([p.visibility for p in points], dtype=np.float32)
    return xyz, vis


def extract_video(path: Path, model_complexity: int):
    """Run Holistic on every frame of one video.

    Returns kp (T,54,3), mask (T,54), pose_vis (T,12), fps, width, height.
    """
    import mediapipe as mp   # imported here so every worker process loads its own copy

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    kps, masks, vises = [], [], []
    with mp.solutions.holistic.Holistic(static_image_mode=False,   # video tracking mode
                                        model_complexity=model_complexity,
                                        refine_face_landmarks=False) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            kp = np.full((N_POINTS, 3), np.nan, dtype=np.float32)    # NaN = missing
            mask = np.zeros(N_POINTS, dtype=np.uint8)
            vis = np.full(len(POSE_IDS), np.nan, dtype=np.float32)
            if result.left_hand_landmarks:
                kp[LEFT], _ = landmarks_to_array(result.left_hand_landmarks)
                mask[LEFT] = 1
            if result.right_hand_landmarks:
                kp[RIGHT], _ = landmarks_to_array(result.right_hand_landmarks)
                mask[RIGHT] = 1
            if result.pose_landmarks:
                kp[POSE], vis = landmarks_to_array(result.pose_landmarks, POSE_IDS)
                mask[POSE] = 1
            kps.append(kp); masks.append(mask); vises.append(vis)
    cap.release()
    if not kps:
        raise IOError(f"no frames could be read from {path}")
    return np.stack(kps), np.stack(masks), np.stack(vises), fps, width, height


def process_one(job: dict) -> tuple[str, str | None, float]:
    """Worker: extract one video and save it. Returns (uid, error or None, seconds)."""
    start = time.time()
    try:
        kp, mask, vis, fps, w, h = extract_video(job["video"], job["model_complexity"])
        out = Path(job["out"])
        tmp = out.with_suffix(".tmp.npz")          # write to a temp file, then rename:
        np.savez_compressed(tmp, kp=kp, mask=mask, pose_vis=vis, fps=fps,   # a crash never
                            width=w, height=h, uid=job["uid"], text=job["text"],  # leaves a
                            signer=job["signer"],                                 # half file
                            model_complexity=job["model_complexity"])
        os.replace(tmp, out)
        return job["uid"], None, time.time() - start
    except Exception:
        return job["uid"], traceback.format_exc(limit=2), time.time() - start


def build_jobs(raw_dir: Path, out_dir: Path, model_complexity: int,
               limit: int | None, seed: int) -> list[dict]:
    """List the videos that still need to be processed (resume support)."""
    ann = pd.read_csv(raw_dir / "fingerspelling_annotations.csv")
    if limit:                                   # random sample for quick tests
        ann = ann.sample(limit, random_state=seed)
    signer_of = {}
    if LABELS.exists():                         # signer ids from our manual labels
        lab = pd.read_csv(LABELS)
        signer_of = dict(zip(lab["uid"], lab["signer"]))
    jobs = []
    for r in ann.itertuples():
        out = out_dir / f"{r.uid}.npz"
        if out.exists():
            continue                            # already done -> skip
        jobs.append({"uid": r.uid, "text": str(r.text), "video": raw_dir / "videos" / f"{r.uid}.mp4",
                     "out": str(out), "signer": signer_of.get(r.uid, "unknown"),
                     "model_complexity": model_complexity})
    return jobs


def check_handedness(npz_dir: Path) -> None:
    """Print how often each hand's wrist is closer to the matching pose wrist.

    If our left/right convention is right, the left-hand wrist (point 0) should be
    near pose LEFT wrist (index 46) and the right-hand wrist (21) near pose RIGHT
    wrist (index 47) in almost every frame.
    """
    match = total = 0
    for f in sorted(npz_dir.glob("*.npz")):
        d = np.load(f)
        kp, w, h = d["kp"].copy(), float(d["width"]), float(d["height"])
        kp[..., 0] *= w; kp[..., 1] *= h          # to pixels so distances are fair
        for hand_wrist, same, other in ((0, 46, 47), (21, 47, 46)):
            d_same = np.linalg.norm(kp[:, hand_wrist, :2] - kp[:, same, :2], axis=1)
            d_other = np.linalg.norm(kp[:, hand_wrist, :2] - kp[:, other, :2], axis=1)
            ok = ~np.isnan(d_same) & ~np.isnan(d_other)
            match += int((d_same[ok] < d_other[ok]).sum()); total += int(ok.sum())
    print(f"handedness check: hand wrist closer to the SAME-side pose wrist in "
          f"{match}/{total} frames ({100 * match / max(total, 1):.1f}%)")


def main(args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(Path(args.raw), out_dir, args.model_complexity, args.limit, args.seed)
    print(f"{len(jobs)} videos to process (finished ones are skipped), "
          f"{args.workers} workers, model_complexity={args.model_complexity}")

    # Load Holistic once here, so the model file (downloaded the first time for
    # complexity 2) is fetched by ONE process, not by all workers at the same time.
    import mediapipe as mp
    mp.solutions.holistic.Holistic(model_complexity=args.model_complexity).close()

    start, failed, seconds = time.time(), [], []
    # "spawn" = every worker is a fresh Python process. The default on Linux ("fork")
    # copies the main process, including MediaPipe's internal threads, which made
    # the workers freeze (deadlock). "spawn" is also what Windows always uses.
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for uid, error, sec in tqdm(pool.imap_unordered(process_one, jobs), total=len(jobs)):
            seconds.append(sec)
            if error:
                failed.append(f"{uid}\t{error.strip().splitlines()[-1]}")
    wall = time.time() - start

    if failed:
        FAILED_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(FAILED_LOG, "a") as f:
            f.write("\n".join(failed) + "\n")
        print(f"{len(failed)} videos failed -> {FAILED_LOG}")
    if jobs:
        print(f"wall time {wall:.1f} s, {wall / len(jobs):.2f} s per video (with "
              f"{args.workers} workers); mean single-video time {np.mean(seconds):.2f} s")
    check_handedness(out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default=str(RAW_DIR))
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--limit", type=int, default=None, help="only N random videos (testing)")
    parser.add_argument("--seed", type=int, default=0, help="seed for --limit sampling")
    main(parser.parse_args())
