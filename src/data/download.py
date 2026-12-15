"""Download the ISL-FS fingerspelling dataset from Hugging Face.

Dataset : salik2610/ISL-Fingerspelling (about 1.8 GB, 1,308 mp4 segments + csv files)
Licence : CC BY-NC 4.0 - research use only, do not redistribute the videos.

Official annotation files (small, ~3.5 MB, no videos), from the authors' own copy
kirandevraj/ISL-Fingerspelling: updated transcripts, signer-independent split, frame-level
letter boundaries. Saved in data/raw/isl_fs_official/.

Usage (from the repo root):
    python -m src.data.download                 # videos -> data/raw/isl_fs/ + official csv/json
    python -m src.data.download --official-only # only the official csv/json files
    python -m src.data.download --out other/dir

Downloading is resumable: if it stops halfway, run the same command again and
files that are already complete are skipped.
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "salik2610/ISL-Fingerspelling"
DEFAULT_OUT = Path("data/raw/isl_fs")
OFFICIAL_REPO_ID = "kirandevraj/ISL-Fingerspelling"
OFFICIAL_OUT = Path("data/raw/isl_fs_official")
OFFICIAL_FILES = ["README.md", "fingerspelling_annotations.csv",
                  "fingerspelling_annotations_updated.csv", "split_info.csv", "signer_split.csv",
                  "letter_annotations.json", "letter_annotations.csv", "letter_timestamps.csv"]


def download_isl_fs(out_dir: Path = DEFAULT_OUT) -> Path:
    """Download the full ISL-FS dataset repo into `out_dir` and return that path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(out_dir),
        max_workers=8,          # parallel downloads
    )
    n_videos = len(list(Path(path).glob("videos/*.mp4")))
    print(f"Done. {n_videos} videos in {path}")
    return Path(path)


def download_official(out_dir: Path = OFFICIAL_OUT) -> Path:
    """Download only the official csv/json annotation files (no videos)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=OFFICIAL_REPO_ID, repo_type="dataset",
                             local_dir=str(out_dir), allow_patterns=OFFICIAL_FILES)
    print(f"Done. Official annotation files in {path}")
    return Path(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--official-only", action="store_true",
                        help="only download the official csv/json files (no videos)")
    args = parser.parse_args()
    if not args.official_only:
        download_isl_fs(args.out)
    download_official()
