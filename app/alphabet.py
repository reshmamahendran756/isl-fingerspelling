"""Alphabet reference page data: one clear example of every letter A-Z, from OUR data only.

Source: the official ISL-FS letter annotations (data/raw/isl_fs_official/letter_annotations.json:
for every segment, the frame where each letter starts and where the next one starts) and our
MediaPipe keypoints (data/keypoints/isl_fs/*.npz). No images, no faces: only the two hands
(21 points each) and the arms (shoulders, elbows, wrists = our pose points 0-5).

How the example of a letter is chosen (pick_instance):
  1. drop instances shorter than 4 frames (annotation noise);
  2. keep the instances of "typical length": between 0.6x and 1.6x the letter's median length;
  3. prefer the train part of the standard split (if the letter has any typical train instance);
  4. take the one with the most frames where BOTH hands are detected; ties -> the steadiest
     hands (least movement inside the letter = clearest hand shape), then closest to the
     median length, then the uid (so the choice is deterministic).

The result is cached in data/cache/alphabet/ (git-ignored; the file name holds a hash of the
inputs and of this file, so a change rebuilds it). Licence: ISL-FS, CC BY-NC 4.0.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LETTERS_FILE = ROOT / "data/raw/isl_fs_official/letter_annotations.json"
KEYPOINT_DIR = ROOT / "data/keypoints/isl_fs"
SPLIT_FILE = ROOT / "data/splits/standard.json"
CACHE_DIR = ROOT / "data/cache/alphabet"

MIN_FRAMES = 4
TYPICAL = (0.6, 1.6)          # allowed length, as a factor of the letter's median length
LEFT, RIGHT, ARM = slice(0, 21), slice(21, 42), slice(42, 48)   # arm = shoulders, elbows, wrists
WRIST_L, WRIST_R = 0, 21


def pick_instance(cands: list[dict]) -> dict | None:
    """Choose the clearest example of one letter.

    cands: dicts with uid, n_frames, both_frac (share of frames with both hands), train (bool),
           motion (mean hand movement per frame, lower = steadier; optional).
    Returns the chosen dict (with 'median_frames' added) or None if nothing is usable."""
    cands = [c for c in cands if c["n_frames"] >= MIN_FRAMES]
    if not cands:
        return None
    med = float(np.median([c["n_frames"] for c in cands]))
    typical = [c for c in cands if TYPICAL[0] * med <= c["n_frames"] <= TYPICAL[1] * med] or cands
    train = [c for c in typical if c["train"]]
    pool = train or typical
    best = min(pool, key=lambda c: (-round(c["both_frac"], 3), round(c.get("motion", 0.0), 5),
                                    abs(c["n_frames"] - med), c["uid"]))
    return {**best, "median_frames": med}


def hand_motion(kp: np.ndarray, mask: np.ndarray) -> float:
    """Mean movement of the detected hand points from one frame to the next, in shoulder
    widths (inf if there are fewer than 2 frames or no hand points to compare)."""
    hands = slice(0, 42)
    xy, m = kp[:, hands, :2], mask[:, hands] == 1
    ok = m[1:] & m[:-1]
    if len(xy) < 2 or not ok.any():
        return float("inf")
    step = np.linalg.norm(xy[1:] - xy[:-1], axis=-1)[ok].mean()
    sh = np.linalg.norm(kp[:, 42, :2] - kp[:, 43, :2], axis=-1)       # shoulder width per frame
    sh = np.nanmedian(np.where(mask[:, 42] & mask[:, 43], sh, np.nan)) if (mask[:, 42] & mask[:, 43]).any() else 1.0
    return float(step / max(sh, 1e-6))


def _points(a: np.ndarray, m: np.ndarray) -> list | None:
    """(N, 3) points + (N,) mask -> [[x, y], ...] rounded, or None if the part is missing."""
    if not m.all():
        return None
    return [[round(float(x), 4), round(float(y), 4)] for x, y in a[:, :2]]


def _cache_file() -> Path:
    h = hashlib.sha1()
    for f in (LETTERS_FILE, SPLIT_FILE, Path(__file__)):
        h.update(f.read_bytes())
    h.update(str(len(list(KEYPOINT_DIR.glob("*.npz")))).encode())
    return CACHE_DIR / f"alphabet_{h.hexdigest()[:10]}.json"


def build_alphabet() -> dict:
    """{'letters': [{letter, uid, start_frame, end_frame, fps, width, height, n_frames,
    both_frac, train, median_frames, n_candidates, frames: [{l, r, arm}, ...]}, ...]}"""
    out = _cache_file()
    if out.exists():
        return json.loads(out.read_text())
    ann = json.loads(LETTERS_FILE.read_text())
    train = set(json.loads(SPLIT_FILE.read_text())["train"])
    cands: dict[str, list] = {}
    files = {}
    for uid, letters in ann.items():
        f = KEYPOINT_DIR / f"{uid}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        kp, mask = d["kp"], d["mask"]
        both = (mask[:, WRIST_L] == 1) & (mask[:, WRIST_R] == 1)
        files[uid] = f
        for seg in letters:
            ch = seg["letter"].lower()
            s, e = int(seg["start_frame"]), min(int(seg["end_frame"]), len(mask))
            if len(ch) != 1 or not ch.isalpha() or not ch.isascii() or e <= s:
                continue
            cands.setdefault(ch, []).append({"uid": uid, "start_frame": s, "end_frame": e, "n_frames": e - s,
                                             "both_frac": float(both[s:e].mean()), "train": uid in train,
                                             "motion": hand_motion(kp[s:e], mask[s:e])})
    result = []
    for ch in "abcdefghijklmnopqrstuvwxyz":
        best = pick_instance(cands.get(ch, []))
        if best is None:
            result.append({"letter": ch, "missing": True})
            continue
        d = np.load(files[best["uid"]])
        kp, mask = d["kp"], d["mask"]
        frames = [{"l": _points(kp[t, LEFT], mask[t, LEFT]), "r": _points(kp[t, RIGHT], mask[t, RIGHT]),
                   "arm": _points(kp[t, ARM], mask[t, ARM])}
                  for t in range(best["start_frame"], best["end_frame"])]
        result.append({"letter": ch, **best, "both_frac": round(best["both_frac"], 3),
                       "motion": round(best["motion"], 4),
                       "n_candidates": len(cands[ch]), "fps": float(d["fps"]),
                       "width": int(d["width"]), "height": int(d["height"]), "frames": frames})
    data = {"source": "ISL-FS (IIIT Hyderabad), CC BY-NC 4.0; official letter annotations + our MediaPipe keypoints",
            "letters": result}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data))
    return data


if __name__ == "__main__":                       # python -m app.alphabet  -> summary table
    for x in build_alphabet()["letters"]:
        if x.get("missing"):
            print(x["letter"], "MISSING")
        else:
            print(f"{x['letter']}  {x['uid']:<22} frames {x['start_frame']:>3}-{x['end_frame']:<3} "
                  f"({x['n_frames']} f, median {x['median_frames']:.0f})  both hands {x['both_frac']:.0%}  "
                  f"motion {x['motion']:.3f}  train={x['train']}  of {x['n_candidates']}")
