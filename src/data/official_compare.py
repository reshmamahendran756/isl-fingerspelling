"""Compare the official ISL-FS annotation files with what we had and built ourselves.

Official files (authors' copy, kirandevraj/ISL-Fingerspelling; download with
`python -m src.data.download --official-only`) -> data/raw/isl_fs_official/

Checks, all written to results/official_dataset/:
  1. uids:        do the official files list exactly our 1,308 segments (and keypoints)?
  2. signers:     confusion table of their signer_00-02 against our face-clustering
                  labels (signer_confusion.csv); agreement on the 1,297 segments we use
  3. splits:      their split_info.csv vs ours, vs our standard.json; their signer split
                  vs the standard split
  4. transcripts: every segment whose updated text differs from the original
                  (changed_transcripts.csv), and how many still differ after our cleaning
  5. letters:     the frame-level letter boundaries fit our keypoint files (frame counts,
                  gaps, overlaps, letters outside our vocabulary)
  6. our clustering labels on the official_signer split (for the record; since
                  2026-12-15 all splits use the official ids)
Summary: results/official_dataset/summary.md

Usage (from the repo root):
    python -m src.data.official_compare
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.letter_labels import IGNORE, frame_targets, load_letter_annotations
from src.data.make_splits import OFFICIAL_DIR, RAW_DIR
from src.data.text import clean_text, has_digit
from src.utils.metrics import edit_distance

OUT = Path("results/official_dataset")
KEYPOINTS = Path("data/keypoints/isl_fs")
SPLITS = Path("data/splits")
CLUSTERING = SPLITS / "signer_labels_clustering.csv"     # our face-clustering labels


def check_uids(ours: set) -> list[str]:
    lines = ["## 1. Segment ids (uids)", ""]
    files = ["fingerspelling_annotations.csv", "fingerspelling_annotations_updated.csv",
             "split_info.csv", "signer_split.csv", "letter_annotations.csv", "letter_timestamps.csv"]
    for f in files:
        u = set(pd.read_csv(OFFICIAL_DIR / f)["uid"])
        lines.append(f"- `{f}`: {len(u)} uids; missing from ours {len(u - ours)}, "
                     f"ours missing from it {len(ours - u)} -> "
                     f"{'MATCH' if u == ours else 'DIFFERENT'}")
    u = set(load_letter_annotations(OFFICIAL_DIR / "letter_annotations.json"))
    lines.append(f"- `letter_annotations.json`: {len(u)} uids -> {'MATCH' if u == ours else 'DIFFERENT'}")
    kp = {p.stem for p in KEYPOINTS.glob("*.npz")}
    lines.append(f"- our keypoint files: {len(kp)} -> {'MATCH' if kp == ours else 'DIFFERENT'}")
    same = pd.read_csv(OFFICIAL_DIR / "fingerspelling_annotations.csv").equals(
        pd.read_csv(RAW_DIR / "fingerspelling_annotations.csv"))
    lines.append(f"- their original `fingerspelling_annotations.csv` is identical to the one we "
                 f"downloaded in Phase 1 (salik2610 copy): {same}")
    return lines + [""]


def signer_confusion() -> list[str]:
    ours = pd.read_csv(CLUSTERING)[["uid", "signer"]]
    theirs = pd.read_csv(OFFICIAL_DIR / "signer_split.csv")
    df = ours.merge(theirs, on="uid", suffixes=("_ours", "_official"))
    tab = pd.crosstab(df["signer_official"], df["signer_ours"], margins=True, margins_name="total")
    tab.to_csv(OUT / "signer_confusion.csv")
    # best one-to-one reading: each official signer -> our signer with most segments
    best = tab.drop(index="total", columns="total").idxmax(axis=1)
    agree = sum(tab.loc[o, s] for o, s in best.items())
    lines = ["## 2. Signers: official (rows) vs our face clustering (columns)", "",
             "Since 2026-12-15 every split uses the official ids (`data/splits/signer_labels.csv`); "
             "the clustering labels are kept in `data/splits/signer_labels_clustering.csv`. "
             "The clustering's small extra group 'S4' is NOT a 4th signer: it is signer_00.", "",
             "Segments per pair (`signer_confusion.csv`):", "", "```", tab.to_string(), "```", ""]
    for o, s in best.items():
        lines.append(f"- {o} = mostly our {s} ({tab.loc[o, s]} of {tab.loc[o, 'total']})")
    lines.append(f"- segments where the official signer and the main matching label agree: "
                 f"{agree} / {len(df)}")
    # list disagreements, so they can be looked at by eye
    df["match"] = df["signer_official"].map(best)
    dis = df[df["signer_ours"] != df["match"]]
    dis.to_csv(OUT / "signer_disagreements.csv", index=False)
    lines.append(f"- segments that do not follow that mapping: {len(dis)} "
                 f"(`signer_disagreements.csv`)")
    # agreement on the segments we actually use (digit segments are dropped everywhere)
    text = pd.read_csv(OFFICIAL_DIR / "fingerspelling_annotations_updated.csv")
    used = set(text.loc[~text["text"].map(has_digit), "uid"])
    du = df[df["uid"].isin(used)]
    # "agree" = the clustering label is the one that corresponds to the official signer
    # (S1 = signer_00, S2 = signer_01, S3 = signer_02; the 'S4' group counts as wrong)
    mapping = {"signer_00": "S1", "signer_01": "S2", "signer_02": "S3"}
    n_agree = int((du["signer_ours"] == du["signer_official"].map(mapping)).sum())
    pct = n_agree / len(du) * 100
    lines += [f"- **agreement on the {len(du)} segments we use: {n_agree} / {len(du)} ({pct:.1f} %)**; "
              f"the {len(du) - n_agree} disagreeing segments:", "",
              "| uid | clustering | official |", "|---|---|---|"]
    for r in dis.sort_values("uid").itertuples():
        lines.append(f"| {r.uid} | {r.signer_ours} | {r.signer_official} |")
    lines += ["", f"For the paper: \"Face clustering agreed with the official labels on "
              f"{pct:.1f}% of segments.\""]
    split_of = theirs.groupby("signer")["split"].agg(lambda s: ",".join(sorted(set(s))))
    lines.append("- official split per signer: " + ", ".join(f"{k} -> {v}" for k, v in split_of.items()))
    return lines + [""]


def compare_splits() -> list[str]:
    ours = pd.read_csv(RAW_DIR / "split_info.csv")
    theirs = pd.read_csv(OFFICIAL_DIR / "split_info.csv")
    m = ours.merge(theirs, on="uid", suffixes=("_ours", "_official"))
    n_diff = int((m["split_ours"] != m["split_official"]).sum())
    std = json.load(open(SPLITS / "standard.json"))
    off_split = dict(zip(theirs["uid"], theirs["split"]))
    tr_ok = all(off_split[u] == "train" for u in std["train"] + std["val"])
    te_ok = all(off_split[u] == "test" for u in std["test"])
    sig = pd.read_csv(OFFICIAL_DIR / "signer_split.csv")
    both = theirs.merge(sig, on="uid", suffixes=("_standard", "_signer"))
    tab = pd.crosstab(both["split_standard"], both["split_signer"])
    ts = pd.read_csv(OFFICIAL_DIR / "letter_timestamps.csv").drop_duplicates("uid")
    ts_ok = (ts.set_index("uid")["standard_split"].sort_index()
             .equals(theirs.set_index("uid")["split"].sort_index()))
    ts_sig_ok = (ts.set_index("uid")["signer_split"].sort_index()
                 .equals(sig.set_index("uid")["split"].sort_index()))
    off = json.load(open(SPLITS / "official_signer.json"))
    return ["## 3. Splits", "",
            f"- official `split_info.csv` vs ours: {len(m)} segments, {n_diff} with a different "
            f"split -> {'IDENTICAL' if n_diff == 0 else 'DIFFERENT'}",
            f"- our `standard.json`: train+val all official train: {tr_ok}; test all official "
            f"test: {te_ok} (sizes {len(std['train'])} / {len(std['val'])} / {len(std['test'])}; "
            f"official 1,104 / 204 minus the 11 digit segments)",
            f"- `letter_timestamps.csv` repeats both splits: standard_split agrees: {ts_ok}; "
            f"signer_split agrees: {ts_sig_ok}",
            "- standard split (rows) vs signer split (columns):", "", "```", tab.to_string(), "```", "",
            f"- new `data/splits/official_signer.json`: train {len(off['train'])} / val "
            f"{len(off['val'])} / test {len(off['test'])} segments (official 810 / 498 minus "
            f"digit segments; val = ~10% of the train source videos)", ""]


def changed_transcripts() -> list[str]:
    old = pd.read_csv(OFFICIAL_DIR / "fingerspelling_annotations.csv")
    new = pd.read_csv(OFFICIAL_DIR / "fingerspelling_annotations_updated.csv")
    m = old.merge(new, on="uid", suffixes=("_old", "_new"))
    m = m.merge(pd.read_csv(OFFICIAL_DIR / "split_info.csv"), on="uid")
    m = m[m["text_old"] != m["text_new"]].copy()
    m["clean_old"] = m["text_old"].map(clean_text)
    m["clean_new"] = m["text_new"].map(clean_text)
    m["has_digit"] = m["text_new"].map(has_digit)

    def kind(r):
        if r.clean_old == r.clean_new:
            return "punctuation only (same after cleaning)"
        if r.clean_old.replace(" ", "") == r.clean_new.replace(" ", ""):
            return "spaces only"
        return "letters"
    m["kind"] = m.apply(kind, axis=1)
    m["char_edits"] = [edit_distance(a, b) for a, b in zip(m["clean_old"], m["clean_new"])]
    cols = ["uid", "split", "text_old", "text_new", "clean_old", "clean_new", "kind",
            "char_edits", "has_digit"]
    m[cols].to_csv(OUT / "changed_transcripts.csv", index=False)

    used = m[~m["has_digit"]]                        # digit segments are dropped anyway
    n_chars = sum(len(clean_text(t)) for t in old.loc[~old["text"].map(has_digit), "text"])
    counts = used["kind"].value_counts()
    lines = ["## 4. Transcripts: original vs updated", "",
             f"- {len(m)} of {len(old)} segments have a different raw text "
             f"(`changed_transcripts.csv`, every one listed)",
             f"- of these, {int(m['has_digit'].sum())} are digit segments that we drop anyway",
             f"- in the {len(used)} segments we use: " +
             ", ".join(f"{k}: {v}" for k, v in counts.items()),
             f"- changes per split (segments we use): " +
             ", ".join(f"{k} {v}" for k, v in used["split"].value_counts().items()),
             f"- character edits after cleaning: {int(used['char_edits'].sum())} over "
             f"{n_chars} characters of the original cleaned text, i.e. the old labels had a "
             f"'CER' of {used['char_edits'].sum() / n_chars * 100:.2f} % against the new ones",
             "- the updated text is used from now on (`configs/base.yaml` data.annotations)", "",
             "Every changed transcript (segments we use; cleaned text):", "",
             "| uid | split | old | new | kind |", "|---|---|---|---|---|"]
    for r in used.itertuples():
        lines.append(f"| {r.uid} | {r.split} | {r.clean_old} | {r.clean_new} | {r.kind} |")
    return lines + [""]


def check_letters() -> list[str]:
    ann = load_letter_annotations(OFFICIAL_DIR / "letter_annotations.json")
    new = pd.read_csv(OFFICIAL_DIR / "fingerspelling_annotations_updated.csv").set_index("uid")["text"]
    rows = []
    for uid, letters in ann.items():
        T = int(np.load(KEYPOINTS / f"{uid}.npz")["kp"].shape[0])
        starts = [s["start_frame"] for s in letters]
        ends = [s["end_frame"] for s in letters]
        y = frame_targets(letters, T)
        rows.append({
            "uid": uid, "frames": T, "letters": len(letters),
            "first_start": starts[0], "last_end": ends[-1],
            "past_end": ends[-1] > T - 1,                        # label beyond our frames
            "unlabelled_tail": max(0, T - 1 - ends[-1]),
            "gaps": sum(1 for a, b in zip(ends, starts[1:]) if b > a),
            "overlaps": sum(1 for a, b in zip(ends, starts[1:]) if b < a),
            "bad_order": any(e < s for s, e in zip(starts, ends)),
            "zero_length": sum(1 for s, e in zip(starts, ends) if e == s),
            "out_of_vocab": sum(1 for s in letters if clean_text(s["letter"]) == "" and s["letter"] != " "),
            "text_matches_updated": "".join(s["letter"] for s in letters) == new[uid],
            "labelled_frames": int((y != IGNORE).sum()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "letter_frames_check.csv", index=False)
    tail = df[df["unlabelled_tail"] > 0]["unlabelled_tail"]
    return ["## 5. Frame-level letter labels vs our keypoint files", "",
            f"- segments: {len(df)}; letter instances: {int(df['letters'].sum())}",
            f"- letters joined = updated transcript: {int(df['text_matches_updated'].sum())} / {len(df)}",
            f"- a letter ends after our last keypoint frame: {int(df['past_end'].sum())} segments",
            f"- annotation stops before our last frame: {len(tail)} segments "
            f"(median {tail.median() if len(tail) else 0:.0f}, max {tail.max() if len(tail) else 0} "
            f"unlabelled frames; they get the 'ignore' label)",
            f"- first letter does not start at frame 0: {int((df['first_start'] > 0).sum())} segments",
            f"- gaps between letters: {int(df['gaps'].sum())}; overlaps: {int(df['overlaps'].sum())}; "
            f"letters ending before they start: {int(df['bad_order'].sum())}; "
            f"zero-length letters: {int(df['zero_length'].sum())}",
            f"- letters outside our vocabulary (digits, punctuation -> 'ignore'): "
            f"{int(df['out_of_vocab'].sum())}",
            f"- frames with a usable label: {int(df['labelled_frames'].sum())} of "
            f"{int(df['frames'].sum())} ({df['labelled_frames'].sum() / df['frames'].sum() * 100:.1f} %)",
            "- loaded by `src/data/letter_labels.py` when `data.letter_labels: true` "
            "(default false; no loss uses them yet)", ""]


def our_signers_on_official_split() -> list[str]:
    off = json.load(open(SPLITS / "official_signer.json"))
    ours = pd.read_csv(CLUSTERING).set_index("uid")["signer"]
    tr = ours[off["train"] + off["val"]].value_counts().to_dict()
    te = ours[off["test"]].value_counts().to_dict()
    shared = set(tr) & set(te)
    return ["## 6. official_signer split seen through our CLUSTERING labels (for the record)", "",
            f"- train+val: {tr}",
            f"- test: {te}",
            f"- our signers on both sides: {sorted(shared) if shared else 'none'}",
            "- All splits now use the official ids, with which no split has a signer leak "
            "(checked by make_splits and train.py).", ""]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ours = set(pd.read_csv(RAW_DIR / "fingerspelling_annotations.csv")["uid"])
    lines = ["# Official ISL-FS files vs our data", "",
             "Written by `python -m src.data.official_compare`. Official files: "
             "huggingface.co/datasets/kirandevraj/ISL-Fingerspelling (CSV/JSON only).", ""]
    for part in (check_uids(ours), signer_confusion(), compare_splits(),
                 changed_transcripts(), check_letters(), our_signers_on_official_split()):
        lines += part
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(l for l in lines if not l.startswith("| ")))   # the table is in the file


if __name__ == "__main__":
    main()
