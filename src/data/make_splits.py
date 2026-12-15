"""Create the train / validation / test split files in data/splits/.

Splits (each is a json file listing segment uids):
  standard.json
      The official ISL-FS split (1,104 train / 204 test, already separated by
      source video). We take ~10% of the TRAIN source videos as validation.
  signer_independent_fold{1,2,3}.json
      Leave-one-signer-out: test = every segment of one signer, train + val = the
      other signers (val = ~10% of their source videos). Needs our manual labels in
      data/splits/signer_labels.csv. Segments labelled "unclear"/"unsure" are left out.
  official_signer.json
      The authors' signer-independent split (signer_split.csv from the ICPR 2026 paper,
      train = signer_00 + signer_01, test = signer_02). Val = ~10% of its TRAIN source
      videos. Leak-checked with THEIR signer ids (the json names the file in
      "signer_labels"). Needs data/raw/isl_fs_official/ (python -m src.data.download
      --official-only).

Why split by SOURCE VIDEO: segments cut from the same news video share the same
person, clothes, lighting and background. If one segment is in train and another in
test, the test is too easy. So a whole source video always goes into one set.

Every split is checked with `check_no_leak` before it is saved.

Usage (from the repo root):
    python -m src.data.make_splits
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src.data.text import has_digit

RAW_DIR = Path("data/raw/isl_fs")
OFFICIAL_DIR = Path("data/raw/isl_fs_official")
# Decision (2026-12-15): the updated transcripts are used from now on. They mark the same
# 11 segments as containing digits, so the splits are unchanged.
ANNOTATIONS = OFFICIAL_DIR / "fingerspelling_annotations_updated.csv"
OFFICIAL_SIGNERS = OFFICIAL_DIR / "signer_split.csv"
SPLIT_DIR = Path("data/splits")
DROPPED_LOG = Path("results/dataset_summary/dropped_digits.txt")
VAL_FRACTION = 0.10
SEED = 0
UNSURE = {"unclear", "unsure"}       # labels that are not a real signer id
# Decision (2026-12-14): fold k tests on FOLD_TEST_SIGNERS[k-1]. S4 (a 4th signer found
# by face clustering, only 7 segments) is too small to be a test signer and is always
# used for training.
FOLD_TEST_SIGNERS = ["S1", "S2", "S3"]
PER_SEGMENT = Path("results/dataset_summary/per_segment.csv")


def load_segments(raw_dir: Path = RAW_DIR, drop_digits: bool = True,
                  annotations: Path = ANNOTATIONS) -> pd.DataFrame:
    """uid, video_id and official split for every segment.

    Segments whose text contains a digit are removed (see text.has_digit).
    """
    ann = pd.read_csv(annotations)
    if drop_digits:
        ann = ann[~ann["text"].map(has_digit)]
    split = pd.read_csv(raw_dir / "split_info.csv")
    df = ann.merge(split, on="uid", how="left")
    df["video_id"] = df["uid"].str[:11]          # YouTube ids are 11 characters
    return df


def split_videos(video_ids, fraction: float, seed: int):
    """Randomly move `fraction` of the source videos to a second group.

    Returns (kept, moved). Sorting first makes the result identical on every machine.
    """
    videos = sorted(set(video_ids))
    rng = random.Random(seed)
    n_moved = max(1, round(fraction * len(videos)))
    moved = set(rng.sample(videos, n_moved))
    return [v for v in videos if v not in moved], sorted(moved)


def check_no_leak(split: dict, segments: pd.DataFrame, signers: dict | None = None) -> None:
    """Assert that train, val and test share no segment, no source video and
    (for signer-independent splits) no test signer. Raises AssertionError on a leak.

    `signers` maps uid -> signer id (only needed for signer-independent splits).
    """
    video_of = dict(zip(segments["uid"], segments["video_id"]))
    sets = {name: set(split[name]) for name in ("train", "val", "test")}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared_uids = sets[a] & sets[b]
            assert not shared_uids, f"{a}/{b} share segments: {sorted(shared_uids)[:5]}"
            shared_videos = {video_of[u] for u in sets[a]} & {video_of[u] for u in sets[b]}
            assert not shared_videos, f"{a}/{b} share source videos: {sorted(shared_videos)[:5]}"
    if signers is not None:
        test_signers = {signers[u] for u in sets["test"]}
        train_signers = {signers[u] for u in sets["train"] | sets["val"]}
        assert not test_signers & train_signers, \
            f"test signer(s) {test_signers & train_signers} also in train/val"
        assert not (test_signers | train_signers) & UNSURE, "unsure labels inside a split"


def make_standard(segments: pd.DataFrame) -> dict:
    """Official split + validation taken from train, by source video."""
    train_seg = segments[segments["split"] == "train"]
    train_videos, val_videos = split_videos(train_seg["video_id"], VAL_FRACTION, SEED)
    val_set = set(val_videos)
    return {
        "name": "standard",
        "description": "Official ISL-FS train/test split; val = ~10% of train source videos",
        "seed": SEED,
        "train": sorted(train_seg.loc[~train_seg["video_id"].isin(val_set), "uid"]),
        "val": sorted(train_seg.loc[train_seg["video_id"].isin(val_set), "uid"]),
        "test": sorted(segments.loc[segments["split"] == "test", "uid"]),
    }


def make_signer_folds(segments: pd.DataFrame, labels: pd.DataFrame) -> list[dict]:
    """One leave-one-signer-out split per signer in FOLD_TEST_SIGNERS.

    Signers not in that list (S4) are always in train/val. Unsure segments are excluded.
    """
    df = segments.merge(labels[["uid", "signer"]], on="uid", how="inner")
    df = df[~df["signer"].isin(UNSURE)]
    folds = []
    for k, test_signer in enumerate(FOLD_TEST_SIGNERS, start=1):
        assert test_signer in set(df["signer"]), f"no segments for test signer {test_signer}"
        rest = df[df["signer"] != test_signer]
        train_videos, val_videos = split_videos(rest["video_id"], VAL_FRACTION, SEED)
        val_set = set(val_videos)
        folds.append({
            "name": f"signer_independent_fold{k}",
            "description": f"Leave-one-signer-out: test signer {test_signer}; "
                           f"val = ~10% of the training signers' source videos",
            "seed": SEED,
            "test_signer": test_signer,
            "train": sorted(rest.loc[~rest["video_id"].isin(val_set), "uid"]),
            "val": sorted(rest.loc[rest["video_id"].isin(val_set), "uid"]),
            "test": sorted(df.loc[df["signer"] == test_signer, "uid"]),
        })
    return folds


def make_official_signer(segments: pd.DataFrame, official: pd.DataFrame) -> dict:
    """The authors' signer-independent split; val = ~10% of its train source videos."""
    df = segments.merge(official[["uid", "signer", "split"]].rename(columns={"split": "signer_split"}),
                        on="uid", how="inner")
    assert len(df) == len(segments), "some segments are missing from signer_split.csv"
    train_seg = df[df["signer_split"] == "train"]
    test_seg = df[df["signer_split"] == "test"]
    train_videos, val_videos = split_videos(train_seg["video_id"], VAL_FRACTION, SEED)
    val_set = set(val_videos)
    return {
        "name": "official_signer",
        "description": "Official ISL-FS signer-independent split (signer_split.csv, ICPR 2026); "
                       "val = ~10% of its train source videos",
        "seed": SEED,
        "test_signer": sorted(set(test_seg["signer"])),
        "signer_labels": str(OFFICIAL_SIGNERS),     # leak check uses THEIR signer ids
        "train": sorted(train_seg.loc[~train_seg["video_id"].isin(val_set), "uid"]),
        "val": sorted(train_seg.loc[train_seg["video_id"].isin(val_set), "uid"]),
        "test": sorted(test_seg["uid"]),
    }


def describe(split: dict, segments: pd.DataFrame, signers: dict | None = None) -> str:
    """One line per part: segments, source videos, minutes (and signers if known)."""
    video_of = dict(zip(segments["uid"], segments["video_id"]))
    minutes = {}
    if PER_SEGMENT.exists():
        seg = pd.read_csv(PER_SEGMENT)
        minutes = dict(zip(seg["uid"], seg["duration_s"] / 60))
    lines = [f"{split['name']}:"]
    for n in ("train", "val", "test"):
        uids = split[n]
        line = (f"  {n:5s} {len(uids):4d} seg / {len({video_of[u] for u in uids}):3d} videos / "
                f"{sum(minutes.get(u, 0) for u in uids):6.2f} min")
        if signers:
            counts = pd.Series([signers[u] for u in uids]).value_counts().sort_index()
            line += "  signers " + str(counts.to_dict())
        lines.append(line)
    return "\n".join(lines)


def main(labels_path: Path, out_dir: Path) -> None:
    segments = load_segments()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Log the segments dropped because their text contains digits
    everything = load_segments(drop_digits=False)
    assert len(everything) == 1308, f"expected 1,308 segments, found {len(everything)}"
    dropped = everything[~everything["uid"].isin(segments["uid"])]
    DROPPED_LOG.parent.mkdir(parents=True, exist_ok=True)
    DROPPED_LOG.write_text("# uid\ttext\tofficial_split  (dropped: text contains digits)\n" + "".join(
        f"{r.uid}\t{r.text}\t{r.split}\n" for r in dropped.itertuples()))
    print(f"dropped {len(dropped)} segments with digits -> {DROPPED_LOG}")

    std = make_standard(segments)
    check_no_leak(std, segments)
    (out_dir / "standard.json").write_text(json.dumps(std, indent=1))
    print("leak check passed ->", describe(std, segments))

    official = pd.read_csv(OFFICIAL_SIGNERS)
    off = make_official_signer(segments, official)
    off_signers = dict(zip(official["uid"], official["signer"]))
    check_no_leak(off, segments, off_signers)
    (out_dir / "official_signer.json").write_text(json.dumps(off, indent=1))
    print("leak check passed ->", describe(off, segments, off_signers))

    if not labels_path.exists():
        print(f"No signer labels at {labels_path}: signer-independent folds NOT created.")
        return
    labels = pd.read_csv(labels_path)
    signers = dict(zip(labels["uid"], labels["signer"]))
    for fold in make_signer_folds(segments, labels):
        check_no_leak(fold, segments, signers)
        (out_dir / f"{fold['name']}.json").write_text(json.dumps(fold, indent=1))
        print("leak check passed ->", describe(fold, segments, signers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=SPLIT_DIR / "signer_labels.csv")
    parser.add_argument("--out", type=Path, default=SPLIT_DIR)
    args = parser.parse_args()
    main(args.labels, args.out)
