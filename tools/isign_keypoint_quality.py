"""Keypoint quality of the iSign segments compared with ISL-FS, and a proposed filter.

Measured on the frames INSIDE each automatic fingerspelling segment (start_sec..end_sec),
not on the +-1 s margins, so the numbers are comparable with ISL-FS (whose videos are the
segment only). Groups: ISL-FS, iSign 300x300 px, iSign larger (~650x720).

Per segment / video: % frames with left, right, both, any hand missing; gap lengths (runs of
consecutive missing frames per hand). Filter proposal: keep a segment if "any hand missing"
is <= X% of its frames, for several X.

Outputs (counts only, no video content):
    results/isign_fs/keypoint_quality.md
    results/isign_fs/segment_quality.csv   (one row per iSign segment)

Usage (from the repo root, after `python -m src.data.extract_keypoints --source isign`):
    python -m tools.isign_keypoint_quality
    python -m tools.isign_keypoint_quality --isign-dir some/other/dir --tag upscale_test
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.keypoint_report import runs

ISL_FS_DIR = Path("data/keypoints/isl_fs")
ISIGN_DIR = Path("data/keypoints/isign_fs")
DET = Path("data/raw/isl_fs_official/automatic_segments_detection.csv")
SW = Path("data/raw/isl_fs_official/automatic_segments_sliding_window.csv")
OUT_DIR = Path("results/isign_fs")
THRESHOLDS = [5, 10, 20, 30, 40, 50]          # max % of frames with a hand missing


def hand_stats(mask: np.ndarray) -> dict:
    """Missing-hand rates and gap lengths for one sequence of frames (mask: T x 54)."""
    left_miss = mask[:, 0] == 0
    right_miss = mask[:, 21] == 0
    gaps = runs(left_miss) + runs(right_miss)
    return {"frames": len(mask),
            "left_pct": 100 * left_miss.mean(), "right_pct": 100 * right_miss.mean(),
            "both_pct": 100 * (left_miss & right_miss).mean(),
            "any_pct": 100 * (left_miss | right_miss).mean(),
            "n_gaps": len(gaps), "gaps_le5": sum(g <= 5 for g in gaps),
            "longest_gap": max(gaps, default=0), "gap_frames": sum(gaps)}


def load_isign_segments() -> pd.DataFrame:
    """All automatic segments (both pipelines) with the word label."""
    det = pd.read_csv(DET)[["uid", "matched_word", "cer", "start_sec", "end_sec"]]
    det = det.rename(columns={"matched_word": "word"}).assign(pipeline="detection")
    sw = pd.read_csv(SW)[["uid", "word", "start_sec", "end_sec"]].assign(pipeline="sliding_window")
    return pd.concat([det, sw], ignore_index=True)


def isign_rows(isign_dir: Path) -> pd.DataFrame:
    """One row per iSign segment whose clip has a keypoint file."""
    segs = load_isign_segments()
    rows = []
    for uid, g in segs.groupby("uid"):
        f = isign_dir / f"{uid}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        fps, w, h = float(d["fps"]), int(d["width"]), int(d["height"])
        t = d["frame_idx"] / fps
        group = "isign_300" if (w, h) == (300, 300) else "isign_large"
        for r in g.itertuples():
            sel = (t >= r.start_sec) & (t < r.end_sec)
            if sel.sum() == 0:
                continue
            rows.append({"uid": uid, "pipeline": r.pipeline, "word": r.word,
                         "start_sec": r.start_sec, "end_sec": r.end_sec, "group": group,
                         "width": w, "height": h, **hand_stats(d["mask"][sel])})
    return pd.DataFrame(rows)


def isl_fs_rows() -> pd.DataFrame:
    rows = []
    for f in sorted(ISL_FS_DIR.glob("*.npz")):
        d = np.load(f)
        rows.append({"uid": f.stem, "group": "isl_fs", **hand_stats(d["mask"])})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Frame-weighted missing rates and gap statistics per group."""
    out = []
    for group, g in df.groupby("group"):
        fr = g["frames"].sum()
        out.append({"group": group, "segments": len(g), "frames": int(fr),
                    **{k: round((g[k] * g["frames"]).sum() / fr, 2)
                       for k in ("left_pct", "right_pct", "both_pct", "any_pct")},
                    "gaps": int(g["n_gaps"].sum()),
                    "gaps_le5_pct": round(100 * g["gaps_le5"].sum() / max(g["n_gaps"].sum(), 1), 1),
                    "median_longest_gap": float(g["longest_gap"].median()),
                    "max_gap": int(g["longest_gap"].max()),
                    "segments_no_missing_pct": round(100 * (g["any_pct"] == 0).mean(), 1)})
    return pd.DataFrame(out)


def filter_table(isign: pd.DataFrame, isl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for x in THRESHOLDS:
        keep = isign[isign["any_pct"] <= x]
        rows.append({"max_any_missing_pct": x,
                     "isign_segments_kept": len(keep),
                     "isign_segments_kept_pct": round(100 * len(keep) / max(len(isign), 1), 1),
                     "isign_clips_kept": keep["uid"].nunique(),
                     "kept_300": int((keep["group"] == "isign_300").sum()),
                     "kept_large": int((keep["group"] == "isign_large").sum()),
                     "isl_fs_videos_passing_pct": round(100 * (isl["any_pct"] <= x).mean(), 1)})
    return pd.DataFrame(rows)


def main(args) -> None:
    isign = isign_rows(Path(args.isign_dir))
    isl = isl_fs_rows()
    summary = summarise(pd.concat([isl, isign], ignore_index=True))
    filt = filter_table(isign, isl)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    isign.to_csv(OUT_DIR / f"segment_quality{tag}.csv", index=False)
    md = [f"# iSign keypoint quality vs ISL-FS{(' (' + args.tag + ')') if args.tag else ''}", "",
          f"Generated by `python -m tools.isign_keypoint_quality` from `{args.isign_dir}` "
          f"({isign['uid'].nunique()} iSign clips, {len(isign)} segments) and `{ISL_FS_DIR}`.",
          "iSign numbers use only the frames inside each automatic segment (not the +-1 s margin).",
          "Rates are % of frames (frame-weighted). A gap = consecutive frames with one hand missing.", "",
          "## Missing hands per group", "", summary.to_markdown(index=False), "",
          "## Filter: keep a segment if a hand is missing in at most X% of its frames", "",
          filt.to_markdown(index=False), ""]
    (OUT_DIR / f"keypoint_quality{tag}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isign-dir", default=str(ISIGN_DIR))
    parser.add_argument("--tag", default="", help="suffix for the output files")
    main(parser.parse_args())
