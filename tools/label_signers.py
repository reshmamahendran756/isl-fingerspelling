"""Signer-labelling tool for ISL-FS (Streamlit app, runs in your browser).

Why: the released ISL-FS has no signer ids, but our signer-independent split
(leave-one-signer-out) needs them. We label each of the 499 source YouTube
videos by looking at one frame.

Two pages:
  1. Label videos     - one frame per source video, click the signer.
  2. Consistency check - 20 random videos with several segments. Frames from the
                         start, middle and end of the video are shown so you can
                         check that the interpreter does not change inside a video.
                         If it does change, you label every segment of that video.

Every click is saved immediately, so you can stop and continue later:
  data/splits/signer_labels.csv             uid, video_id, signer, source
        source = "video"   -> label came from the video-level frame
        source = "segment" -> label set per segment (videos marked "different")
  data/splits/signer_consistency_check.csv  video_id, n_segments, result

Run from the repo root:
    streamlit run tools/label_signers.py
"""
import os
import random
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

RAW_DIR = Path("data/raw/isl_fs")
VIDEO_DIR = RAW_DIR / "videos"
THUMB_DIR = Path("data/cache/signer_thumbs")          # small jpgs, not in git
# The output path can be changed with an environment variable (used for testing)
LABELS_PATH = Path(os.environ.get("SIGNER_LABELS_PATH", "data/splits/signer_labels.csv"))
CHECK_PATH = LABELS_PATH.with_name("signer_consistency_check.csv")

N_CHECK_VIDEOS = 20      # how many multi-segment videos to check
CHECK_SEED = 0           # fixed seed -> the same 20 videos every time
DEFAULT_SIGNERS = ["S1", "S2", "S3"]
UNCLEAR = "unclear"
COLUMNS = 5              # thumbnails per row on page 1


# ---------------------------------------------------------------- data helpers
@st.cache_data
def load_segments() -> pd.DataFrame:
    """All segments with their source video id and segment index, sorted."""
    df = pd.read_csv(RAW_DIR / "fingerspelling_annotations.csv")
    df["video_id"] = df["uid"].str[:11]            # YouTube ids are 11 characters
    df["seg_index"] = df["uid"].str[-3:].astype(int)
    return df.sort_values(["video_id", "seg_index"]).reset_index(drop=True)


def read_frame(uid: str, position: str):
    """Return one frame (BGR image) from a segment video: start, middle or end."""
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{uid}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # The very last frame of an mp4 sometimes fails to decode, so stay 3 frames before it
    index = {"start": 0, "middle": n // 2, "end": max(n - 3, 0)}[position]
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:                                     # fall back to the first frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def thumbnail(uid: str, position: str = "middle") -> str | None:
    """Path to a cached small jpg of the frame (created the first time it is needed)."""
    path = THUMB_DIR / f"{uid}_{position}.jpg"
    if not path.exists():
        frame = read_frame(uid, position)
        if frame is None:
            return None
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (int(w * 260 / h), 260))   # 260 px high, keep aspect
        cv2.imwrite(str(path), frame)
    return str(path)


@st.cache_data
def pick_check_videos(segments: pd.DataFrame) -> list[str]:
    """Randomly (fixed seed) choose the videos for the consistency check."""
    counts = segments["video_id"].value_counts()
    multi = sorted(counts[counts >= 2].index)
    return random.Random(CHECK_SEED).sample(multi, min(N_CHECK_VIDEOS, len(multi)))


# ------------------------------------------------------------- saving/loading
def load_state(segments: pd.DataFrame) -> None:
    """Load saved labels into st.session_state (only once per browser session)."""
    if "video_labels" in st.session_state:
        return
    video_labels, segment_labels, checks = {}, {}, {}
    if LABELS_PATH.exists():
        saved = pd.read_csv(LABELS_PATH)
        for r in saved.itertuples():
            if r.source == "video":
                video_labels[r.video_id] = r.signer
            else:
                segment_labels[r.uid] = r.signer
    if CHECK_PATH.exists():
        checks = dict(pd.read_csv(CHECK_PATH)[["video_id", "result"]].values)
    st.session_state.video_labels = video_labels      # video_id -> signer
    st.session_state.segment_labels = segment_labels  # uid -> signer (overrides video label)
    st.session_state.checks = checks                  # video_id -> "same" / "different"
    used = set(video_labels.values()) | set(segment_labels.values())
    st.session_state.signers = sorted(set(DEFAULT_SIGNERS) | used - {UNCLEAR})


def save(segments: pd.DataFrame) -> None:
    """Write signer_labels.csv (one row per labelled segment) and the check csv."""
    rows = []
    for r in segments.itertuples():
        if r.uid in st.session_state.segment_labels:
            rows.append((r.uid, r.video_id, st.session_state.segment_labels[r.uid], "segment"))
        elif r.video_id in st.session_state.video_labels:
            rows.append((r.uid, r.video_id, st.session_state.video_labels[r.video_id], "video"))
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["uid", "video_id", "signer", "source"]).to_csv(LABELS_PATH, index=False)

    n_seg = segments["video_id"].value_counts()
    checks = [(v, int(n_seg[v]), res) for v, res in st.session_state.checks.items()]
    pd.DataFrame(checks, columns=["video_id", "n_segments", "result"]).to_csv(CHECK_PATH, index=False)


def signer_radio(key: str, current: str | None, on_change, args) -> None:
    """A row of one-click buttons: the signer ids + 'unclear'."""
    options = st.session_state.signers + [UNCLEAR]
    st.radio("signer", options, key=key, horizontal=True, label_visibility="collapsed",
             index=options.index(current) if current in options else None,
             on_change=on_change, args=args)


# --------------------------------------------------------------------- pages
def page_label_videos(segments: pd.DataFrame) -> None:
    """Page 1: one frame per source video."""
    st.header("1. Label each source video")
    st.write("Click the signer under each frame. Use the same id for the same person "
             "everywhere. Pick **unclear** if you cannot tell. Saved automatically.")

    def on_change(video_id):
        st.session_state.video_labels[video_id] = st.session_state[f"v_{video_id}"]
        save(segments)

    first = segments.groupby("video_id").first()            # first segment of each video
    n_seg = segments["video_id"].value_counts()
    videos = list(first.index)
    if st.checkbox("Show only unlabelled videos", value=True):
        videos = [v for v in videos if v not in st.session_state.video_labels]
    if not videos:
        st.success("All videos are labelled. Now do page 2 (consistency check).")
        return

    per_page = st.select_slider("Videos per page", [10, 20, 30, 50], value=20)
    n_pages = (len(videos) - 1) // per_page + 1
    page = st.number_input(f"Page (1-{n_pages})", 1, n_pages, 1) - 1
    shown = videos[page * per_page:(page + 1) * per_page]

    for start in range(0, len(shown), COLUMNS):
        for col, video_id in zip(st.columns(COLUMNS), shown[start:start + COLUMNS]):
            with col:
                img = thumbnail(first.loc[video_id, "uid"], "middle")
                if img:
                    st.image(img)
                st.caption(f"{video_id} · {n_seg[video_id]} segment(s)")
                if st.session_state.checks.get(video_id) == "different":
                    st.warning("Interpreter changes: labelled per segment on page 2")
                else:
                    signer_radio(f"v_{video_id}", st.session_state.video_labels.get(video_id),
                                 on_change, (video_id,))


def page_consistency(segments: pd.DataFrame) -> None:
    """Page 2: does the interpreter stay the same within a source video?"""
    st.header("2. Consistency check")
    check_videos = pick_check_videos(segments)
    done = [v for v in check_videos if v in st.session_state.checks]
    n_diff = sum(st.session_state.checks[v] == "different" for v in done)
    st.write(f"{len(done)}/{len(check_videos)} videos checked, "
             f"{n_diff} with a different interpreter. For each video: is it the same "
             "person in the start, middle and end frames?")

    def on_check(video_id):
        st.session_state.checks[video_id] = st.session_state[f"c_{video_id}"]
        save(segments)

    def on_segment(uid):
        st.session_state.segment_labels[uid] = st.session_state[f"s_{uid}"]
        save(segments)

    for video_id in check_videos:
        segs = segments[segments["video_id"] == video_id]["uid"].tolist()
        # start of the first segment, middle of the middle segment, end of the last segment
        frames = [(segs[0], "start"), (segs[len(segs) // 2], "middle"), (segs[-1], "end")]
        st.subheader(f"{video_id} ({len(segs)} segments)")
        for col, (uid, pos) in zip(st.columns(3), frames):
            with col:
                img = thumbnail(uid, pos)
                if img:
                    st.image(img, width=220)
                st.caption(f"{pos} of {uid}")
        st.radio("Same interpreter in all three?", ["same", "different"],
                 key=f"c_{video_id}", horizontal=True,
                 index=["same", "different"].index(st.session_state.checks[video_id])
                 if video_id in st.session_state.checks else None,
                 on_change=on_check, args=(video_id,))

        if st.session_state.checks.get(video_id) == "different":
            st.warning("Label every segment of this video:")
            for start in range(0, len(segs), COLUMNS):
                for col, uid in zip(st.columns(COLUMNS), segs[start:start + COLUMNS]):
                    with col:
                        img = thumbnail(uid, "middle")
                        if img:
                            st.image(img)
                        st.caption(uid)
                        signer_radio(f"s_{uid}", st.session_state.segment_labels.get(uid),
                                     on_segment, (uid,))
        st.divider()


def sidebar(segments: pd.DataFrame) -> str:
    """Progress, signer ids and page selection."""
    st.sidebar.title("ISL-FS signer labels")
    page = st.sidebar.radio("Page", ["1. Label videos", "2. Consistency check"])

    n_videos = segments["video_id"].nunique()
    labels = st.session_state.video_labels
    st.sidebar.progress(len(labels) / n_videos, f"{len(labels)}/{n_videos} videos labelled")
    counts = pd.Series(list(labels.values()), dtype=str).value_counts()
    st.sidebar.write("Videos per signer:", counts.to_dict())

    st.sidebar.write("**Signer ids**: " + ", ".join(st.session_state.signers))
    new = st.sidebar.text_input("Add a signer id (e.g. S4)")
    if st.sidebar.button("Add") and new.strip() and new.strip() not in st.session_state.signers:
        st.session_state.signers.append(new.strip())
        st.rerun()
    st.sidebar.caption(f"Saving to {LABELS_PATH}")
    return page


def main() -> None:
    st.set_page_config(page_title="ISL-FS signer labels", layout="wide")
    segments = load_segments()
    load_state(segments)
    page = sidebar(segments)
    if page.startswith("1"):
        page_label_videos(segments)
    else:
        page_consistency(segments)


main()
