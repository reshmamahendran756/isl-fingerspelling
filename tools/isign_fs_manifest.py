"""Build the list of iSign clips we need for the extra (weakly labelled) fingerspelling data.

Input (public CSVs from the ISL-FS Hugging Face repo, in data/raw/isl_fs_official/):
    automatic_segments_detection.csv       7,479 segments (uid, source_id, matched_word, ...)
    automatic_segments_sliding_window.csv  7,833 segments (uid = iSign clip id, word, ...)
Optional: data/raw/isign_fs/meta/iSign_v1.1.csv (to check every clip id exists in iSign).

LEAK CHECK (CLAUDE.md "Data rules"):
    iSign and ISL-FS both come from the same YouTube news videos. An iSign clip whose
    SOURCE VIDEO is in the validation or test set of ANY of our split files would leak
    test content into training. Because the leave-one-signer-out folds put almost every
    ISL-FS video in some val/test set, we flag per split AND exclude a clip if its source
    video is in val/test of ANY split. Video-level exclusion is stricter than a time-range
    check (it removes every time range of that video), so no time mapping is needed.
    NOT covered: the same interpreters (signers) appear in iSign; see docs/DATASET.md.

Output: data/raw/isign_fs/manifest.csv (one row per needed clip) and a summary JSON in
results/isign_fs/manifest_summary.json (counts only, no video content).

Usage (from the repo root):
    python -m tools.isign_fs_manifest
"""
import json
import re
from pathlib import Path

import pandas as pd

OFFICIAL = Path("data/raw/isl_fs_official")
ISL_FS_TIMES = Path("data/raw/isl_fs/localization_timestamps.csv")
SPLITS_DIR = Path("data/splits")
ISIGN_CSV = Path("data/raw/isign_fs/meta/iSign_v1.1.csv")
OUT_MANIFEST = Path("data/raw/isign_fs/manifest.csv")
OUT_SUMMARY = Path("results/isign_fs/manifest_summary.json")

# YouTube ids are 11 characters; iSign uids are "<video_id>-<sequence>".
# Most clip ids look like "<11-char YouTube id>--<n>", a few use iSign's own 12-char ids.
YT_CLIP = re.compile(r"^(.{11})-(-?\d+)$")


def source_of(clip_uid: str) -> str:
    """Return the source video id of an iSign clip id."""
    m = YT_CLIP.match(clip_uid)
    if m:
        return m.group(1)
    return clip_uid.rsplit("-", 1)[0]


def main() -> None:
    det = pd.read_csv(OFFICIAL / "automatic_segments_detection.csv")
    sw = pd.read_csv(OFFICIAL / "automatic_segments_sliding_window.csv")

    # Check our source rule against the detection CSV, which gives source_id explicitly.
    wrong = det[det["uid"].map(source_of) != det["source_id"]]
    if len(wrong):
        print(f"WARNING: source rule disagrees on {len(wrong)} detection rows, e.g.:")
        print(wrong[["uid", "source_id"]].head())

    det_clips = set(det["uid"])
    sw_clips = set(sw["uid"])
    clips = sorted(det_clips | sw_clips)

    # ISL-FS source videos and per-split val/test videos
    isl_fs_videos = set(pd.read_csv(ISL_FS_TIMES)["video_id"])
    heldout = {}   # split name -> set of source videos in val or test
    for f in sorted(SPLITS_DIR.glob("*.json")):
        split = json.loads(f.read_text())
        heldout[f.stem] = {u.rsplit("_seg", 1)[0] for k in ("val", "test") for u in split[k]}

    rows = []
    for uid in clips:
        src = source_of(uid)
        row = {
            "clip_uid": uid,
            "source_video": src,
            "in_detection": uid in det_clips,
            "in_sliding_window": uid in sw_clips,
            "source_in_isl_fs": src in isl_fs_videos,
        }
        for name, vids in heldout.items():
            row[f"leak_{name}"] = src in vids
        row["exclude"] = any(row[f"leak_{n}"] for n in heldout)
        rows.append(row)
    man = pd.DataFrame(rows)

    # Optional: check every clip exists in the iSign CSV
    missing_in_isign = None
    if ISIGN_CSV.exists():
        isign_uids = set(pd.read_csv(ISIGN_CSV, usecols=["uid"])["uid"].astype(str))
        man["in_isign_csv"] = man["clip_uid"].isin(isign_uids)
        missing_in_isign = int((~man["in_isign_csv"]).sum())

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(OUT_MANIFEST, index=False)

    keep = man[~man["exclude"]]
    summary = {
        "clips_needed_total": len(man),
        "clips_detection": len(det_clips),
        "clips_sliding_window": len(sw_clips),
        "clips_in_both": len(det_clips & sw_clips),
        "source_videos": int(man["source_video"].nunique()),
        "source_videos_also_in_isl_fs": int(man.loc[man["source_in_isl_fs"], "source_video"].nunique()),
        "clips_from_isl_fs_videos": int(man["source_in_isl_fs"].sum()),
        "clips_flagged_per_split": {n: int(man[f"leak_{n}"].sum()) for n in heldout},
        "clips_excluded": int(man["exclude"].sum()),
        "clips_kept": len(keep),
        "source_videos_kept": int(keep["source_video"].nunique()),
        "detection_segments_kept": int(det["uid"].isin(keep["clip_uid"]).sum()),
        "sliding_window_segments_kept": int(sw["uid"].isin(keep["clip_uid"]).sum()),
        "clips_missing_from_isign_csv": missing_in_isign,
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"manifest -> {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
