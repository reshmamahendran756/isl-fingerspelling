"""Download the ISL-FS fingerspelling dataset from Hugging Face.

Dataset : salik2610/ISL-Fingerspelling (about 1.8 GB, 1,308 mp4 segments + csv files)
Licence : CC BY-NC 4.0 - research use only, do not redistribute the videos.

Usage (from the repo root):
    python -m src.data.download                 # downloads into data/raw/isl_fs/
    python -m src.data.download --out other/dir

Downloading is resumable: if it stops halfway, run the same command again and
files that are already complete are skipped.
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "salik2610/ISL-Fingerspelling"
DEFAULT_OUT = Path("data/raw/isl_fs")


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    args = parser.parse_args()
    download_isl_fs(args.out)
