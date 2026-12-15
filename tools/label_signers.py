"""Signer-label verification app for ISL-FS (Streamlit, runs in your browser).

The labels were first made automatically by face clustering
(src/signers/cluster_faces.py). This app lets you check and correct them.

Pages:
  Clusters  one section per cluster. Thumbnails (one frame per segment) are sorted
            with the LEAST typical segments first, so mistakes show up at the top.
            Each thumbnail has a dropdown to move it to another signer or "unsure".
            "Rename cluster" and "Merge cluster into..." change the AUTO labels of a
            whole cluster (manual labels are never touched).
  Flagged   segments the clustering was unsure about, with their 3 frames side by
            side. Pick the signer, or press "Confirm" if the label is right.
  Summary   segments and minutes per signer, and counts of manual / auto / unsure.

Every change is saved immediately to data/splits/signer_labels_clustering.csv
(columns: uid, video_id, signer, label_source, cluster_id, flagged_reason).
A label you set or confirm by hand becomes label_source = "manual".

Run from the repo root:
    streamlit run tools/label_signers.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

LABELS_PATH = Path(os.environ.get("SIGNER_LABELS_PATH", "data/splits/signer_labels_clustering.csv"))
FRAME_DIR = Path("data/cache/signer_frames")
EMB_FILE = Path("data/cache/signer_faces/embeddings.npz")
PER_SEGMENT = Path("results/dataset_summary/per_segment.csv")
UNSURE = "unsure"
COLUMNS = 6
PER_PAGE = 36


# ----------------------------------------------------------------- loading
@st.cache_data(max_entries=2000)
def thumbnail(uid: str, k: int = 1, width: int = 170) -> np.ndarray | None:
    """Frame k of a segment as a small RGB numpy array (shown with st.image)."""
    path = FRAME_DIR / f"{uid}_{k}.jpg"
    if not path.exists():
        return None
    img = Image.open(path).convert("RGB")
    img.thumbnail((width, 10_000))                     # keep aspect ratio
    return np.asarray(img)


@st.cache_data
def distance_to_centre(uids: tuple, clusters: tuple) -> dict:
    """Cosine distance of each segment's face embedding to its cluster centre."""
    if not EMB_FILE.exists():
        return {}
    d = np.load(EMB_FILE)
    index = {u: i for i, u in enumerate(d["uid"].astype(str))}
    emb = d["seg_emb"]
    rows = np.array([index[u] for u in uids])
    cl = np.array(clusters)
    out = {}
    for c in set(clusters):
        e = emb[rows[cl == c]]
        centre = e.mean(axis=0)
        centre /= np.linalg.norm(centre)
        for u, dist in zip(np.array(uids)[cl == c], 1 - e @ centre):
            out[u] = float(dist)
    return out


@st.cache_data
def minutes_per_uid() -> dict:
    """Segment duration in minutes (from the Phase 1 inspection)."""
    if not PER_SEGMENT.exists():
        return {}
    seg = pd.read_csv(PER_SEGMENT)
    return dict(zip(seg["uid"], seg["duration_s"] / 60))


def load_labels() -> None:
    """Read the labels csv into session state once per browser session."""
    if "df" not in st.session_state:
        df = pd.read_csv(LABELS_PATH, keep_default_na=False)
        df["cluster_id"] = df["cluster_id"].astype(int)
        st.session_state.df = df
        st.session_state.ver = 0       # bumps after bulk changes so dropdowns refresh


def save() -> None:
    """Write the labels to disk (called after every change)."""
    st.session_state.df.to_csv(LABELS_PATH, index=False)


def signer_options() -> list[str]:
    """All signer names in use, plus 'unsure'."""
    names = sorted(set(st.session_state.df["signer"]) - {UNSURE})
    return names + [UNSURE]


def cluster_name(cluster_id: int) -> str:
    """The name of a cluster = most common signer among its AUTO rows."""
    df = st.session_state.df
    auto = df[(df["cluster_id"] == cluster_id) & (df["label_source"] == "auto")]["signer"]
    return auto.mode().iloc[0] if len(auto) else f"C{cluster_id}"


# ------------------------------------------------------------------ actions
def set_label(uid: str, key: str) -> None:
    """Dropdown callback: store the chosen signer as a manual label."""
    df = st.session_state.df
    df.loc[df["uid"] == uid, ["signer", "label_source"]] = [st.session_state[key], "manual"]
    save()


def confirm(uid: str) -> None:
    """'Confirm' button: the current label is right -> make it manual."""
    df = st.session_state.df
    df.loc[df["uid"] == uid, "label_source"] = "manual"
    save()


def rename_cluster(cluster_id: int, new_name: str) -> None:
    """Give every AUTO row of a cluster a new signer name."""
    new_name = new_name.strip()
    if not new_name:
        return
    df = st.session_state.df
    df.loc[(df["cluster_id"] == cluster_id) & (df["label_source"] == "auto"), "signer"] = new_name
    st.session_state.ver += 1
    save()


# -------------------------------------------------------------------- pages
def labelled_grid(rows: pd.DataFrame, dist: dict) -> None:
    """Thumbnail grid with a signer dropdown under each image."""
    options = signer_options()
    for start in range(0, len(rows), COLUMNS):
        for col, r in zip(st.columns(COLUMNS), rows.iloc[start:start + COLUMNS].itertuples()):
            with col:
                img = thumbnail(r.uid)
                if img is not None:
                    st.image(img)
                tag = "✋ manual" if r.label_source == "manual" else "auto"
                st.caption(f"{r.uid} · {tag} · d={dist.get(r.uid, float('nan')):.2f}"
                           + (f" · ⚑ {r.flagged_reason}" if r.flagged_reason else ""))
                key = f"sel_{r.uid}_{st.session_state.ver}"
                st.selectbox("signer", options, key=key, label_visibility="collapsed",
                             index=options.index(r.signer) if r.signer in options else None,
                             on_change=set_label, args=(r.uid, key))


def page_clusters(dist: dict) -> None:
    st.header("Clusters")
    st.write("One section per face cluster. Thumbnails are sorted with the **least typical "
             "segments first** (largest distance `d` to the cluster centre), so check the top "
             "of each section carefully. Use the dropdown to move a single segment.")
    df = st.session_state.df
    clusters = sorted(df["cluster_id"].unique())
    for c in clusters:
        rows = df[df["cluster_id"] == c].copy()
        rows["d"] = rows["uid"].map(dist)
        rows = rows.sort_values("d", ascending=False)
        counts = rows["signer"].value_counts().to_dict()
        with st.expander(f"Cluster {c} → **{cluster_name(c)}** · {len(rows)} segments · "
                         f"labels now: {counts}", expanded=len(clusters) <= 4):
            a, b = st.columns(2)
            with a:
                new = st.text_input("New name for this cluster (e.g. S1)", key=f"rn_{c}")
                if st.button("Rename cluster", key=f"rnb_{c}"):
                    rename_cluster(c, new); st.rerun()
            with b:
                # plain text options, mapped back to the cluster id
                others = {f"cluster {o} ({cluster_name(o)})": o for o in clusters if o != c}
                target = st.selectbox("Merge this cluster into", list(others), key=f"mg_{c}")
                if st.button("Merge cluster into...", key=f"mgb_{c}") and target is not None:
                    rename_cluster(c, cluster_name(others[target])); st.rerun()

            n_pages = (len(rows) - 1) // PER_PAGE + 1
            page = st.number_input(f"Page (1-{n_pages})", 1, n_pages, 1, key=f"pg_{c}") - 1
            labelled_grid(rows.iloc[page * PER_PAGE:(page + 1) * PER_PAGE], dist)


def page_flagged(dist: dict) -> None:
    st.header("Flagged segments")
    df = st.session_state.df
    flagged = df[df["flagged_reason"] != ""]
    todo = flagged[flagged["label_source"] == "auto"]
    st.write(f"{len(flagged)} flagged segments, **{len(todo)} still to check**. For each: "
             "pick the right signer, or press **Confirm** if the label is already right. "
             "Both make it a manual label.")
    show = todo if st.checkbox("Show only segments still to check", value=True) else flagged
    if show.empty:
        st.success("Nothing left to check here.")
        return
    n_pages = (len(show) - 1) // 12 + 1
    page = st.number_input(f"Page (1-{n_pages})", 1, n_pages, 1) - 1
    options = signer_options()
    for r in show.iloc[page * 12:(page + 1) * 12].itertuples():
        st.markdown(f"**{r.uid}** · cluster {r.cluster_id} · now **{r.signer}** ({r.label_source}) "
                    f"· reason: `{r.flagged_reason}` · d={dist.get(r.uid, float('nan')):.2f}")
        cols = st.columns([1, 1, 1, 1.2])
        for k, col in enumerate(cols[:3]):
            img = thumbnail(r.uid, k, width=220)
            if img is not None:
                col.image(img, caption=["20%", "50%", "80%"][k])
        with cols[3]:
            key = f"fl_{r.uid}_{st.session_state.ver}"
            st.selectbox("signer", options, key=key,
                         index=options.index(r.signer) if r.signer in options else None,
                         on_change=set_label, args=(r.uid, key))
            st.button("Confirm", key=f"ok_{r.uid}", on_click=confirm, args=(r.uid,))
        st.divider()


def page_summary() -> None:
    st.header("Summary")
    df = st.session_state.df.copy()
    df["minutes"] = df["uid"].map(minutes_per_uid())
    table = df.groupby("signer").agg(segments=("uid", "count"),
                                     source_videos=("video_id", "nunique"),
                                     minutes=("minutes", "sum"))
    table["minutes"] = table["minutes"].round(2)
    st.dataframe(table)
    flagged_todo = ((df["flagged_reason"] != "") & (df["label_source"] == "auto")).sum()
    st.write(f"- Manual labels: **{(df['label_source'] == 'manual').sum()}**\n"
             f"- Auto labels: **{(df['label_source'] == 'auto').sum()}**\n"
             f"- Unsure: **{(df['signer'] == UNSURE).sum()}**\n"
             f"- Flagged and not yet checked: **{flagged_todo}**")
    multi = df.groupby("video_id")["signer"].nunique()
    if (multi > 1).any():
        st.warning(f"Source videos with more than one signer: {sorted(multi[multi > 1].index)}")


def main() -> None:
    st.set_page_config(page_title="ISL-FS signer labels", layout="wide")
    if not LABELS_PATH.exists():
        st.error(f"{LABELS_PATH} not found. Run `python -m src.signers.cluster_faces` first.")
        return
    load_labels()
    df = st.session_state.df
    dist = distance_to_centre(tuple(df["uid"]), tuple(df["cluster_id"]))

    st.sidebar.title("ISL-FS signer labels")
    page = st.sidebar.radio("Page", ["Clusters", "Flagged", "Summary"])
    st.sidebar.write(f"Manual: {(df['label_source'] == 'manual').sum()} · "
                     f"Auto: {(df['label_source'] == 'auto').sum()} · "
                     f"Unsure: {(df['signer'] == UNSURE).sum()}")
    st.sidebar.caption(f"Saving every change to {LABELS_PATH}")
    if page == "Clusters":
        page_clusters(dist)
    elif page == "Flagged":
        page_flagged(dist)
    else:
        page_summary()


main()
