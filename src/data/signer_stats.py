"""Report segments and total minutes per signer from our signer labels.

Run this AFTER labelling with tools/label_signers.py and after
src/data/inspect_dataset.py (which measures each segment's duration).

Outputs:
  results/dataset_summary/signer_stats.csv   one row per signer
  results/dataset_summary/signer_stats.md    readable summary + label coverage checks

Usage (from the repo root):
    python -m src.data.signer_stats
"""
import argparse
from pathlib import Path

import pandas as pd

LABELS = Path("data/splits/signer_labels.csv")
CHECKS = Path("data/splits/signer_consistency_check.csv")
PER_SEGMENT = Path("results/dataset_summary/per_segment.csv")
OUT_DIR = Path("results/dataset_summary")


def signer_table(labels: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """Per signer: source videos, segments, minutes, official train/test segments."""
    # per_segment.csv has a placeholder 'signer' column ("unknown"); replace it with our labels
    df = segments.drop(columns=["signer"], errors="ignore")
    df = df.merge(labels[["uid", "signer"]], on="uid", how="inner")
    table = df.groupby("signer").agg(
        source_videos=("video_id", "nunique"),
        segments=("uid", "count"),
        minutes=("duration_s", lambda s: round(s.sum() / 60, 2)),
        letters=("n_letters", "sum"),
        train_segments=("split", lambda s: int((s == "train").sum())),
        test_segments=("split", lambda s: int((s == "test").sum())),
    )
    table["percent_segments"] = (100 * table["segments"] / table["segments"].sum()).round(1)
    return table.sort_values("segments", ascending=False)


def main(labels_path: Path, checks_path: Path, per_segment_path: Path, out_dir: Path) -> None:
    labels = pd.read_csv(labels_path)
    segments = pd.read_csv(per_segment_path)
    table = signer_table(labels, segments)

    # Coverage checks: every segment should have exactly one usable label
    missing = sorted(set(segments["uid"]) - set(labels["uid"]))
    unclear = labels[labels["signer"].isin(["unsure", "unclear"])]
    lines = ["# Signer statistics (from our manual labels)", "",
             f"Labels: `{labels_path}`", "",
             table.to_markdown(), "",
             "## Label coverage",
             f"- Segments labelled: {len(labels)} / {len(segments)}",
             f"- Segments without a label: {len(missing)}"
             + (f" (first 10: {missing[:10]})" if missing else ""),
             f"- Segments labelled 'unsure': {len(unclear)}",
             f"- Segments labelled per segment (video marked 'different'): "
             f"{int((labels['source'] == 'segment').sum())}"]

    if checks_path.exists():
        checks = pd.read_csv(checks_path)
        n_diff = int((checks["result"] == "different").sum())
        lines += ["", "## Consistency check (interpreter constant within a source video?)",
                  f"- Videos checked: {len(checks)}, same: {len(checks) - n_diff}, "
                  f"different: {n_diff}"]

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "signer_stats.csv")
    (out_dir / "signer_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--checks", type=Path, default=CHECKS)
    parser.add_argument("--per-segment", type=Path, default=PER_SEGMENT)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    a = parser.parse_args()
    main(a.labels, a.checks, a.per_segment, a.out)
