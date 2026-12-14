"""Quality report for the extracted keypoints: where does MediaPipe lose the hands?

Measures, from the .npz files made by extract_keypoints.py:
  1. % of frames with the left hand / right hand / both hands missing
     (overall and per signer).
  2. Per letter: a ROUGH guess. We have no frame-level letter labels, so we assume the
     letters are spread evenly over the video: frame t belongs to character
     floor(t / T * n_chars). Good enough to spot letters that are much worse than others.
  3. Gaps: a "gap" is a run of consecutive frames where a hand is missing.
     Longest gap per video (histogram) and how many gaps are <= 5 frames (short gaps
     are the ones we plan to fill by interpolation).
  4. Do hands get lost when they touch? Holistic's POSE wrists are usually still
     found when a hand is lost, so we bin every frame by the wrist-to-wrist distance
     (in shoulder widths) and compute the missing-hand rate per bin. We also compare
     the distance between the two hands in normal frames with the distance in the
     last frame before a hand disappears.
  5. Handedness check: frames where a hand's wrist is closer to the OTHER pose wrist.
  6. Overlay videos (keypoints drawn on the video) for 5 random videos and the 5
     videos with the most missing hands.

Outputs in results/keypoints/:
  numbers.md (all numbers; summary.md is the hand-written interpretation),
  per_video.csv, per_signer.csv, per_letter.csv, wrist_distance.csv,
  pose_hand_distance.csv, longest_gap_hist.png, per_letter.png, wrist_distance.png,
  pose_hand_distance.png, overlays/*.mp4

Usage (from the repo root):
    python -m src.data.keypoint_report
    python -m src.data.keypoint_report --kp some/dir --out some/out --no-overlays
"""
import argparse
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.text import clean_text

KP_DIR = Path("data/keypoints/isl_fs")
VIDEO_DIR = Path("data/raw/isl_fs/videos")
LABELS = Path("data/splits/signer_labels.csv")
OUT_DIR = Path("results/keypoints")
SHORT_GAP = 5                      # gaps up to this length will be interpolated later

# Indices in our 54-point layout (see extract_keypoints.py)
L_WRIST, R_WRIST = 0, 21           # hand wrists
P_L_SHOULDER, P_R_SHOULDER = 42, 43
P_L_WRIST, P_R_WRIST = 46, 47      # pose wrists
DIST_BINS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, np.inf]   # in shoulder widths
# Pose model's own rough hand points (still found when a hand model loses the hand):
# left side wrist/pinky/index/thumb = 46, 48, 50, 52; right side = 47, 49, 51, 53.
POSE_LEFT_HAND, POSE_RIGHT_HAND = [46, 48, 50, 52], [47, 49, 51, 53]
CONTACT_BINS = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, np.inf]  # in shoulder widths


# ------------------------------------------------------------------ helpers
def load_npz(path: Path) -> dict:
    """Load one keypoint file; also return xy in pixels (so x and y use the same unit)."""
    d = np.load(path)
    xy = d["kp"][..., :2].copy()
    xy[..., 0] *= float(d["width"])
    xy[..., 1] *= float(d["height"])
    return {"uid": str(d["uid"]), "text": str(d["text"]), "signer": str(d["signer"]),
            "mask": d["mask"], "xy": xy}


def runs(missing: np.ndarray) -> list[int]:
    """Lengths of consecutive runs of True. [F,T,T,F,T] -> [2, 1]"""
    lengths, n = [], 0
    for m in missing:
        if m:
            n += 1
        elif n:
            lengths.append(n); n = 0
    if n:
        lengths.append(n)
    return lengths


def min_hand_distance(xy: np.ndarray) -> np.ndarray:
    """Per frame: smallest distance between any left-hand point and any right-hand point."""
    left, right = xy[:, 0:21], xy[:, 21:42]
    diff = left[:, :, None, :] - right[:, None, :, :]          # (T, 21, 21, 2)
    return np.sqrt((diff ** 2).sum(-1)).min(axis=(1, 2))        # NaN if a hand is missing


# ------------------------------------------------------------- analysis
def analyse(kp_dir: Path, signer_of: dict):
    """Go through every file once and collect per-video, per-letter and per-frame data."""
    videos, letters, frames, before_loss = [], [], [], []
    files = sorted(kp_dir.glob("*.npz"))
    for f in tqdm(files, desc="analysing"):
        d = load_npz(f)
        mask, xy = d["mask"], d["xy"]
        T = len(mask)
        left_miss, right_miss = mask[:, L_WRIST] == 0, mask[:, R_WRIST] == 0
        pose_ok = mask[:, P_L_WRIST] == 1
        signer = signer_of.get(d["uid"], d["signer"])

        # Handedness: hand wrist closer to the other side's pose wrist?
        def wrong_side(hand, same, other):
            d_same = np.linalg.norm(xy[:, hand] - xy[:, same], axis=1)
            d_other = np.linalg.norm(xy[:, hand] - xy[:, other], axis=1)
            return int(np.nansum(d_other < d_same))
        swapped = wrong_side(L_WRIST, P_L_WRIST, P_R_WRIST) + wrong_side(R_WRIST, P_R_WRIST, P_L_WRIST)

        left_gaps, right_gaps = runs(left_miss), runs(right_miss)
        videos.append({
            "uid": d["uid"], "signer": signer, "frames": T,
            "left_missing_pct": 100 * left_miss.mean(),
            "right_missing_pct": 100 * right_miss.mean(),
            "both_missing_pct": 100 * (left_miss & right_miss).mean(),
            "any_missing_pct": 100 * (left_miss | right_miss).mean(),
            "pose_missing_pct": 100 * (~pose_ok).mean(),
            "longest_gap_left": max(left_gaps, default=0),
            "longest_gap_right": max(right_gaps, default=0),
            "gaps": left_gaps + right_gaps,
            "handedness_suspect_frames": swapped,
        })

        # Shoulder width in pixels (median over the video) to make distances comparable
        shoulder = np.nanmedian(np.linalg.norm(xy[:, P_L_SHOULDER] - xy[:, P_R_SHOULDER], axis=1))
        wrist_dist = np.linalg.norm(xy[:, P_L_WRIST] - xy[:, P_R_WRIST], axis=1) / shoulder
        # Contact proxy: closest pair of pose hand points (left side vs right side).
        # Fingertips can touch the other hand while the wrists are still far apart, so
        # this is a better "are the hands touching?" measure than wrist distance.
        diff = xy[:, POSE_LEFT_HAND][:, :, None] - xy[:, POSE_RIGHT_HAND][:, None, :]
        pose_hand_dist = np.sqrt((diff ** 2).sum(-1)).min(axis=(1, 2)) / shoulder
        hand_dist = min_hand_distance(xy) / shoulder

        def wrong_side_frames(hand, same, other):
            d_same = np.linalg.norm(xy[:, hand] - xy[:, same], axis=1)
            d_other = np.linalg.norm(xy[:, hand] - xy[:, other], axis=1)
            return np.nan_to_num(d_other < d_same, nan=0).astype(bool)
        swapped_frame = (wrong_side_frames(L_WRIST, P_L_WRIST, P_R_WRIST)
                         | wrong_side_frames(R_WRIST, P_R_WRIST, P_L_WRIST))
        for t in range(T):
            frames.append((wrist_dist[t], pose_hand_dist[t], left_miss[t], right_miss[t],
                           swapped_frame[t], t, hand_dist[t]))

        # Hand-to-hand distance in the last frame before a hand disappears
        lost = (left_miss | right_miss)
        for t in range(1, T):
            if lost[t] and not lost[t - 1]:
                before_loss.append(hand_dist[t - 1])

        # Rough per-letter position: spread the characters evenly over the frames
        text = clean_text(d["text"])
        if text:
            idx = np.minimum((np.arange(T) * len(text)) // T, len(text) - 1)
            for t in range(T):
                ch = text[idx[t]]
                if ch != " ":
                    letters.append((ch, left_miss[t], right_miss[t]))

        videos[-1]["median_hand_dist"] = float(np.nanmedian(hand_dist)) if (~lost).any() else np.nan
        videos[-1]["_hand_dist"] = hand_dist[~lost]
    return videos, letters, frames, before_loss


def rates(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Frame-weighted missing rates per group."""
    g = df.groupby(by)
    out = pd.DataFrame({
        "frames": g.size(),
        "left_missing_pct": 100 * g["left"].mean(),
        "right_missing_pct": 100 * g["right"].mean(),
        "both_missing_pct": 100 * g.apply(lambda x: (x["left"] & x["right"]).mean(), include_groups=False),
        "any_missing_pct": 100 * g.apply(lambda x: (x["left"] | x["right"]).mean(), include_groups=False),
    })
    return out.round(2)


# --------------------------------------------------------------- overlays
def draw_overlay(uid: str, kp_dir: Path, out_path: Path) -> None:
    """Draw hands (green = left, blue = right) and arm points on the original video."""
    import mediapipe as mp
    connections = mp.solutions.hands.HAND_CONNECTIONS
    d = load_npz(kp_dir / f"{uid}.npz")
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{uid}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    colours = {0: (0, 200, 0), 21: (255, 120, 0)}          # BGR: left green, right blue
    for t in range(len(d["mask"])):
        ok, frame = cap.read()
        if not ok:
            break
        xy, mask = d["xy"][t], d["mask"][t]
        for start, name in ((0, "L"), (21, "R")):
            if mask[start]:
                pts = xy[start:start + 21].astype(int)
                for a, b in connections:
                    cv2.line(frame, tuple(pts[a]), tuple(pts[b]), colours[start], 2)
            else:
                y = 30 if name == "L" else 60
                cv2.putText(frame, f"{name} hand MISSING", (10, y), 0, 0.8, (0, 0, 255), 2)
        for p in range(42, 54):                             # arm points in orange
            if mask[p]:
                cv2.circle(frame, tuple(xy[p].astype(int)), 4, (0, 165, 255), -1)
        cv2.putText(frame, f"{d['text']}  frame {t}", (10, h - 15), 0, 0.7, (255, 255, 255), 2)
        writer.write(frame)
    cap.release(); writer.release()


# ------------------------------------------------------------------ main
def main(kp_dir: Path, out_dir: Path, overlays: bool, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    signer_of = {}
    if LABELS.exists():
        lab = pd.read_csv(LABELS)
        signer_of = dict(zip(lab["uid"], lab["signer"]))

    videos, letters, frames, before_loss = analyse(kp_dir, signer_of)
    vdf = pd.DataFrame(videos)
    all_gaps = np.concatenate([np.array(g, dtype=int) for g in vdf["gaps"]]) if len(vdf) else np.array([])
    typical_hand_dist = np.concatenate(list(vdf["_hand_dist"]))
    vdf.drop(columns=["gaps", "_hand_dist"]).round(2).to_csv(out_dir / "per_video.csv", index=False)

    # Per frame table for overall / per signer rates
    fdf = pd.DataFrame([(v["signer"],) for v in videos for _ in range(v["frames"])], columns=["signer"])
    fr = pd.DataFrame(frames, columns=["wrist_dist", "hand_dist", "left", "right", "swapped", "t", "hand_model_dist"])
    fdf = pd.concat([fdf, fr], axis=1)
    fdf["all"] = "all"
    overall = rates(fdf, "all")
    per_signer = rates(fdf, "signer"); per_signer.to_csv(out_dir / "per_signer.csv")
    per_letter = rates(pd.DataFrame(letters, columns=["letter", "left", "right"]), "letter")
    per_letter.to_csv(out_dir / "per_letter.csv")

    # Missing rate vs wrist-to-wrist distance (frames with a pose only)
    wd = fdf.dropna(subset=["wrist_dist"]).copy()
    wd["bin"] = pd.cut(wd["wrist_dist"], DIST_BINS, right=False)
    by_dist = rates(wd, "bin"); by_dist.to_csv(out_dir / "wrist_distance.csv")

    # Same, by the pose hand-to-hand contact proxy; also: what share of ALL lost-hand
    # frames falls in each bin (a high rate in a rare bin explains few losses overall)
    hd = fdf.dropna(subset=["hand_dist"]).copy()
    hd["bin"] = pd.cut(hd["hand_dist"], CONTACT_BINS, right=False)
    hd["any"] = hd["left"] | hd["right"]
    by_contact = rates(hd, "bin")
    by_contact["share_of_frames_pct"] = (100 * by_contact["frames"] / by_contact["frames"].sum()).round(2)
    by_contact["share_of_lost_frames_pct"] = (100 * hd.groupby("bin", observed=False)["any"].sum()
                                              / hd["any"].sum()).round(2)
    by_contact.to_csv(out_dir / "pose_hand_distance.csv")

    # ----- plots
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist([vdf["longest_gap_left"], vdf["longest_gap_right"]], bins=30, label=["left", "right"])
    ax.set_xlabel("longest run of missing frames in a video"); ax.set_ylabel("videos"); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "longest_gap_hist.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    pl = per_letter.sort_values("any_missing_pct", ascending=False)
    ax.bar(pl.index, pl["any_missing_pct"], color="#4C72B0")
    ax.set_ylabel("% frames with a hand missing"); ax.set_title("Missing hand by letter (rough position estimate)")
    fig.tight_layout(); fig.savefig(out_dir / "per_letter.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = [str(b) for b in by_dist.index]
    ax.plot(labels, by_dist["left_missing_pct"], "o-", label="left missing")
    ax.plot(labels, by_dist["right_missing_pct"], "s-", label="right missing")
    ax.set_xlabel("pose wrist-to-wrist distance (shoulder widths)"); ax.set_ylabel("% frames")
    ax.tick_params(axis="x", rotation=30); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "wrist_distance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = [str(b) for b in by_contact.index]
    ax.plot(labels, by_contact["left_missing_pct"], "o-", label="left missing")
    ax.plot(labels, by_contact["right_missing_pct"], "s-", label="right missing")
    ax.set_xlabel("closest pose hand points, left vs right (shoulder widths)"); ax.set_ylabel("% frames")
    ax.tick_params(axis="x", rotation=30); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "pose_hand_distance.png", dpi=150); plt.close(fig)

    # ----- extra numbers used in summary.md
    anyl = fdf["left"] | fdf["right"]
    close = fdf["wrist_dist"] < 0.5
    both_found = fdf["hand_model_dist"].dropna()
    first = fdf["t"] < 3
    extra = [
        f"- Wrists < 0.5 shoulder widths apart: {100 * close.mean():.1f}% of frames, holding "
        f"{100 * anyl[close].sum() / anyl.sum():.1f}% of all lost-hand frames; missing rate "
        f"{100 * anyl[close].mean():.2f}% vs {100 * anyl[~close].mean():.2f}% when further apart.",
        f"- Frames with both hands found: {100 * (both_found < 0.05).mean():.1f}% have the two hands' "
        f"closest points < 0.05 shoulder widths apart (nearly touching, but still tracked).",
        f"- Frames where either hand is on the 'wrong' side: {int(fdf['swapped'].sum())} "
        f"({100 * fdf['swapped'].mean():.2f}% of frames); {100 * close[fdf['swapped']].mean():.1f}% "
        f"of them have the wrists < 0.5 shoulder widths apart.",
        f"- Missing rate in the first 3 frames of a clip: {100 * anyl[first].mean():.2f}% vs "
        f"{100 * anyl[~first].mean():.2f}% later (tracking warm-up).",
    ]

    # ----- overlays
    overlay_uids = []
    if overlays and len(vdf):
        (out_dir / "overlays").mkdir(exist_ok=True)
        rnd = random.Random(seed).sample(sorted(vdf["uid"]), min(5, len(vdf)))
        worst = vdf.sort_values("any_missing_pct", ascending=False)["uid"].head(5).tolist()
        for kind, uids in (("random", rnd), ("worst", worst)):
            for uid in uids:
                draw_overlay(uid, kp_dir, out_dir / "overlays" / f"{kind}_{uid}.mp4")
                overlay_uids.append(f"{kind}: {uid}")

    # ----- summary (numbers only; interpretation is written after looking at them)
    o = overall.iloc[0]
    n_gaps = len(all_gaps)
    lines = [
        "# Keypoint quality report (MediaPipe Holistic)", "",
        f"Generated by `python -m src.data.keypoint_report` from `{kp_dir}`.", "",
        "## How often is a hand missing?",
        f"- Videos: {len(vdf)}, frames: {int(o['frames'])}",
        f"- Left hand missing in {o['left_missing_pct']:.2f}% of frames, right hand in "
        f"{o['right_missing_pct']:.2f}%, both hands in {o['both_missing_pct']:.2f}%, "
        f"at least one hand in {o['any_missing_pct']:.2f}%.",
        f"- Pose (body) missing in {100 * fdf['wrist_dist'].isna().mean():.2f}% of frames.",
        f"- Videos with no missing hand at all: {int((vdf['any_missing_pct'] == 0).sum())}",
        "", "### Per signer", per_signer.to_markdown(), "",
        "## Gaps (runs of consecutive missing frames, per hand)",
        f"- Number of gaps: {n_gaps}; gaps of <= {SHORT_GAP} frames: "
        f"{int((all_gaps <= SHORT_GAP).sum())} ({100 * (all_gaps <= SHORT_GAP).mean():.1f}% of gaps), "
        f"covering {100 * all_gaps[all_gaps <= SHORT_GAP].sum() / max(all_gaps.sum(), 1):.1f}% of missing frames."
        if n_gaps else "- No gaps.",
        f"- Longest gap in any video: {int(max(all_gaps, default=0))} frames.",
        "- Histogram: `longest_gap_hist.png`", "",
        "## Are hands lost when they are close / touching?",
        "Missing-hand rate by pose wrist-to-wrist distance (in shoulder widths):", "",
        by_dist.to_markdown(), "",
        "Missing-hand rate by the contact proxy (closest pose hand points, left vs right):", "",
        by_contact.to_markdown(), "",
        f"- Hand-to-hand distance (closest points, shoulder widths) in normal frames: median "
        f"{np.median(typical_hand_dist):.3f}; in the last frame before a hand disappears: median "
        f"{np.median(before_loss):.3f} (n = {len(before_loss)} losses)."
        if len(before_loss) and len(typical_hand_dist) else "- Not enough losses to compare.",
        "",
        "## Per letter (rough guess from position in the word)",
        "Worst 5: " + ", ".join(f"{c} {r:.1f}%" for c, r in
                               per_letter['any_missing_pct'].sort_values(ascending=False).head(5).items()),
        " | Best 5: " + ", ".join(f"{c} {r:.1f}%" for c, r in
                                  per_letter['any_missing_pct'].sort_values().head(5).items()),
        "Full table: `per_letter.csv`, plot: `per_letter.png`", "",
        "## Handedness",
        f"- Frames where a hand's wrist is closer to the OTHER side's pose wrist: "
        f"{int(vdf['handedness_suspect_frames'].sum())} (left+right hand frames counted separately)",
        "", "## Extra measurements", *extra,
        "", "## Overlay videos (`overlays/`)", *[f"- {u}" for u in overlay_uids],
    ]
    (out_dir / "numbers.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kp", type=Path, default=KP_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--no-overlays", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    main(a.kp, a.out, not a.no_overlays, a.seed)
