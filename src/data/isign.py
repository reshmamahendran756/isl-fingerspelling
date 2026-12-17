"""iSign as a SECOND training source (weakly labelled fingerspelling segments).

What one iSign "segment" is
    The ISL-FS authors found fingerspelling automatically inside iSign clips, in two ways
    (public CSVs in data/raw/isl_fs_official/):
      automatic_segments_detection.csv       label = `matched_word` (the word from the
                                              sentence transcript); "Name (initials:ab)"
                                              -> "ab", because only the initials are spelled
      automatic_segments_sliding_window.csv  label = `word`
    We do NOT use the detector's own `transcription` as the label: it is a model guess.
    When the same clip has a detection and a sliding-window segment with the same cleaned
    text and overlapping times, it is one segment: we keep the detection one.

Same preprocessing as ISL-FS
    Our keypoint file for a clip (data/keypoints/isign_fs/<clip>.npz) holds only the frames
    of the segment windows (+-1 s). For one segment we keep the rows whose time
    (frame_idx / fps) is inside [start_sec, end_sec], so a segment looks like an ISL-FS
    video (which is the segment only). Then the SAME clean_and_normalize + frame_features.
    Text: the SAME clean_text; segments with digits are dropped (as for ISL-FS).

Which clips may be used (leak check, part 1: source video)
    Only manifest rows with exclude == False (their source video is in no val/test set of
    ANY split; tools/isign_fs_manifest.py). check_no_leak_isign() checks this again against
    the split that is actually trained.
Counts: `python -m src.data.isign` -> results/isign_fs/segments_summary.json
Signer leak check (part 2) is NOT done yet: iSign shows the same interpreters, so the
    signer-independent splits must not use iSign until the signer labels exist
    (require_split_allowed()).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.text import clean_text, has_digit

OFFICIAL = Path("data/raw/isl_fs_official")
DEFAULTS = {
    "isign_keypoint_dir": "data/keypoints/isign_fs",
    "isign_manifest": "data/raw/isign_fs/manifest.csv",
    "isign_detection_csv": str(OFFICIAL / "automatic_segments_detection.csv"),
    "isign_sliding_csv": str(OFFICIAL / "automatic_segments_sliding_window.csv"),
}
# splits that may use iSign now; the signer folds wait for the iSign signer labels
ALLOWED_SPLITS = {"standard"}
INITIALS = re.compile(r"\(initials:\s*([^)]*)\)", re.IGNORECASE)


def data_path(cfg: dict, key: str) -> Path:
    """A path from cfg["data"], with the default above if the config does not set it."""
    return Path(cfg["data"].get(key, DEFAULTS[key]))


def detection_label(matched_word: str) -> str:
    """'Swami Sivananda (initials:ss)' -> 'ss'; 'sylhet' -> 'sylhet' (raw, not cleaned)."""
    m = INITIALS.search(str(matched_word))
    return m.group(1) if m else str(matched_word)


def require_split_allowed(split_name: str) -> None:
    """Stop with a clear message if iSign would be used on a split it may not be used on yet."""
    if split_name not in ALLOWED_SPLITS:
        raise ValueError(
            f"data.use_isign is not allowed on split '{split_name}' yet. iSign shows the same "
            "news interpreters as ISL-FS, so a signer-independent split could see its TEST "
            "signer in training. The iSign signer labels (face clustering matched to "
            "signer_00/01/02, docs/DATASET.md 'Leak check, part 2') are not done yet. "
            "Use split 'standard', or set data.use_isign: false.")


def overlaps(a_start, a_end, b_start, b_end) -> bool:
    return a_start < b_end and b_start < a_end


def load_segments(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """All usable iSign segments. Returns (table, counts).

    Table columns: uid ("isign:<clip>:<det|sw><n>"), clip_uid, source_video, method,
    raw_text, text, start_sec, end_sec. Counts say how many were dropped and why.
    """
    manifest = pd.read_csv(data_path(cfg, "isign_manifest"))
    kept = manifest[~manifest["exclude"].astype(bool)].set_index("clip_uid")["source_video"]

    det = pd.read_csv(data_path(cfg, "isign_detection_csv"))
    sw = pd.read_csv(data_path(cfg, "isign_sliding_csv"))
    rows = []
    for i, r in det.iterrows():
        rows.append({"clip_uid": r["uid"], "method": "det", "n": i,
                     "raw_text": detection_label(r["matched_word"]),
                     "start_sec": float(r["start_sec"]), "end_sec": float(r["end_sec"])})
    for i, r in sw.iterrows():
        rows.append({"clip_uid": r["uid"], "method": "sw", "n": i, "raw_text": str(r["word"]),
                     "start_sec": float(r["start_sec"]), "end_sec": float(r["end_sec"])})
    df = pd.DataFrame(rows)
    counts = {"segments_in_csvs": len(df)}

    df = df[df["clip_uid"].isin(kept.index)].copy()                 # leak check part 1
    counts["after_manifest_exclude"] = len(df)
    digits = df["raw_text"].map(has_digit)
    counts["dropped_digits"] = int(digits.sum())
    df = df[~digits].copy()
    df["text"] = df["raw_text"].map(clean_text)
    empty = df["text"] == ""
    counts["dropped_empty_text"] = int(empty.sum())
    df = df[~empty].copy()

    # one segment, found by both methods -> keep the detection one
    det_rows = df[df["method"] == "det"].groupby(["clip_uid", "text"])
    drop = []
    for i, r in df[df["method"] == "sw"].iterrows():
        key = (r["clip_uid"], r["text"])
        if key in det_rows.groups:
            same = det_rows.get_group(key)
            if any(overlaps(r["start_sec"], r["end_sec"], s, e)
                   for s, e in zip(same["start_sec"], same["end_sec"])):
                drop.append(i)
    counts["dropped_duplicate_det_sw"] = len(drop)
    df = df.drop(index=drop)

    df["source_video"] = df["clip_uid"].map(kept)
    df["uid"] = "isign:" + df["clip_uid"] + ":" + df["method"] + df["n"].astype(str)
    df = df.sort_values("uid").reset_index(drop=True)
    counts["segments_kept"] = len(df)
    counts["clips_kept"] = int(df["clip_uid"].nunique())
    return df[["uid", "clip_uid", "source_video", "method", "raw_text", "text",
               "start_sec", "end_sec"]], counts


def cut_segment(d: dict, start_sec: float, end_sec: float) -> dict:
    """Rows of one clip's keypoint file whose time is inside [start_sec, end_sec].
    Returns a dict in the ISL-FS file format (kp, mask, pose_vis, fps, width, height)."""
    t = d["frame_idx"] / float(d["fps"])
    keep = (t >= start_sec) & (t <= end_sec)
    return {"kp": d["kp"][keep], "mask": d["mask"][keep], "pose_vis": d["pose_vis"][keep],
            "fps": d["fps"], "width": d["width"], "height": d["height"]}


def hand_missing_pct(mask: np.ndarray, kind: str = "any") -> float:
    """% of frames (mask T x 54) where a hand is missing: kind "any" = at least one of the
    two hands, "both" = no hand at all. Point 0 / 21 = left / right wrist."""
    if len(mask) == 0:
        return 100.0
    left, right = mask[:, 0] == 0, mask[:, 21] == 0
    miss = (left | right) if kind == "any" else (left & right)
    return 100.0 * float(miss.mean())


def quality_filter(segs: pd.DataFrame, kp_dir: Path, max_pct: float, kind: str = "any"):
    """Drop segments whose frames miss a hand too often (weak keypoints). Returns
    (kept segments, dropped count). Reads every clip file once (fast: only masks)."""
    keep = []
    for clip, group in segs.groupby("clip_uid", sort=False):
        try:
            d = np.load(kp_dir / f"{clip}.npz")
            t, mask = d["frame_idx"] / float(d["fps"]), d["mask"]
        except (OSError, ValueError, EOFError, KeyError):
            continue
        for r in group.itertuples():
            sel = (t >= r.start_sec) & (t <= r.end_sec)
            if hand_missing_pct(mask[sel], kind) <= max_pct:
                keep.append(r.Index)
    kept = segs.loc[sorted(keep)].reset_index(drop=True)
    return kept, len(segs) - len(kept)


def video_of_isl_fs_uid(uid: str) -> str:
    """ISL-FS segment uid 'Azzs12Fapes_seg000' -> source video 'Azzs12Fapes'."""
    return uid.rsplit("_seg", 1)[0]


def check_no_leak_isign(split: dict, isign: pd.DataFrame, isl_fs_videos: dict | None = None) -> None:
    """Leak check for the iSign part of a training set (raises AssertionError).

    - no iSign segment comes from a source video of this split's val or test set;
    - iSign uids never clash with ISL-FS uids (they all start with 'isign:');
    - a signer-independent split is refused (signer labels for iSign do not exist yet).
    isl_fs_videos: ISL-FS uid -> source video (default: taken from the uid).
    """
    def video(u):
        return isl_fs_videos[u] if isl_fs_videos and u in isl_fs_videos else video_of_isl_fs_uid(u)
    held_out = {video(u) for part in ("val", "test") for u in split.get(part, [])}
    leaked = sorted(set(isign["source_video"]) & held_out)
    assert not leaked, f"iSign training segments come from val/test source videos: {leaked[:5]}"
    assert isign["uid"].str.startswith("isign:").all(), "iSign uids must start with 'isign:'"
    all_isl = {u for part in ("train", "val", "test") for u in split.get(part, [])}
    assert not all_isl & set(isign["uid"]), "an iSign uid is also an ISL-FS uid"
    assert "test_signer" not in split, \
        "iSign on a signer-independent split: no iSign signer labels yet (leak check part 2)"


def main(out: Path = Path("results/isign_fs/segments_summary.json")) -> None:
    """Count the usable iSign segments (and how many already have keypoints); save the counts."""
    import json
    cfg = {"data": {}}
    segs, counts = load_segments(cfg)
    kp_dir = data_path(cfg, "isign_keypoint_dir")
    files = {c: kp_dir / f"{c}.npz" for c in segs["clip_uid"].unique()}
    counts["clips_with_keypoints"] = sum(p.exists() and p.stat().st_size > 0 for p in files.values())
    counts["clips_with_empty_file"] = sum(p.exists() and p.stat().st_size == 0 for p in files.values())
    counts["segments_by_method"] = segs["method"].value_counts().to_dict()
    counts["letters_total"] = int(segs["text"].str.replace(" ", "").str.len().sum())
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(counts, open(out, "w"), indent=1)
    print(json.dumps(counts, indent=1), "\n->", out)


if __name__ == "__main__":
    main()
