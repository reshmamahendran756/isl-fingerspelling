"""Data augmentation for keypoint sequences (TRAIN SET ONLY).

Augmentation = random, label-preserving changes to a training example, so the model
sees more variety (other speeds, camera angles, body sizes, positions, a left-handed
signer, MediaPipe losing a hand ...) and generalises better to new signers.

Order (in `augment_sample`):
  on cleaned + normalised keypoints, BEFORE features are computed (so distances and
  velocities stay consistent with the moved points):
    speed (time resample), mirror, rotate, scale, shift, jitter, hand dropout
  on the finished feature matrix:
    time mask (blank out short spans of frames)

Missing points always stay missing (value 0, mask 0).

Run this file to save before/after pictures of every augmentation:
    python -m src.data.augment          # -> results/augment_check/*.png
"""
import numpy as np

from src.data.preprocess import LEFT, MIRROR_INDEX, RIGHT


def _rezero(coords, mask):
    """Keep missing points at exactly 0."""
    return np.where(mask[..., None] == 1, coords, 0.0).astype(np.float32)


def speed(coords, mask, rng, lo=0.7, hi=1.3, min_len=1):
    """Play the sequence faster (factor > 1, fewer frames) or slower (< 1, more frames).
    Positions are linearly interpolated in time where both neighbours exist; the mask
    comes from the nearest original frame. Never shorter than `min_len` frames (CTC needs
    at least as many frames as output symbols)."""
    T = len(coords)
    factor = rng.uniform(lo, hi)
    new_T = max(int(round(T / factor)), min_len, 2)
    t = np.linspace(0, T - 1, new_T)
    t0 = np.floor(t).astype(int)
    t1 = np.minimum(t0 + 1, T - 1)
    w = (t - t0)[:, None, None]
    near = np.where(w[:, 0, 0] < 0.5, t0, t1)
    both = (mask[t0] == 1) & (mask[t1] == 1)
    out = np.where(both[..., None], (1 - w) * coords[t0] + w * coords[t1], coords[near])
    new_mask = mask[near].copy()
    return _rezero(out, new_mask), new_mask


def mirror(coords, mask):
    """Mirror image: flip x and swap every left point with its right partner (hands and
    arms), as if a left-handed person signed. Applying it twice gives the original."""
    out = coords[:, MIRROR_INDEX].copy()
    out[..., 0] *= -1
    return _rezero(out, mask[:, MIRROR_INDEX]), mask[:, MIRROR_INDEX].copy()


def rotate(coords, mask, rng, max_deg=15):
    """Rotate x, y around the origin (the shoulder midpoint) by up to +-max_deg."""
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    out = coords.copy()
    out[..., :2] = coords[..., :2] @ rot.T
    return _rezero(out, mask), mask


def scale(coords, mask, rng, lo=0.8, hi=1.2):
    """Make the whole body bigger or smaller."""
    return _rezero(coords * rng.uniform(lo, hi), mask), mask


def shift(coords, mask, rng, max_shift=0.1):
    """Move everything by up to +-max_shift shoulder widths in x and y."""
    out = coords.copy()
    out[..., :2] += rng.uniform(-max_shift, max_shift, size=2).astype(np.float32)
    return _rezero(out, mask), mask


def jitter(coords, mask, rng, std=0.01):
    """Add small random noise to every point (like a shakier keypoint detector)."""
    return _rezero(coords + rng.normal(0, std, coords.shape).astype(np.float32), mask), mask


def hand_dropout(coords, mask, rng, min_len=5, max_len=15, p_right=0.75):
    """Remove one whole hand for a short random span of frames, like MediaPipe losing
    it. The right hand is chosen more often (Phase 2: it is lost ~3x more often)."""
    T = len(coords)
    length = int(rng.integers(min_len, max_len + 1))
    if T <= length:
        return coords, mask
    start = int(rng.integers(0, T - length + 1))
    block = RIGHT if rng.random() < p_right else LEFT
    mask = mask.copy()
    mask[start:start + length, block] = 0
    return _rezero(coords, mask), mask


def time_mask(features, rng, max_spans=2, max_frac=0.1):
    """Blank out (set to 0) up to `max_spans` short spans of frames in the feature matrix,
    each at most `max_frac` of the sequence, so the model learns to use context."""
    features = features.copy()
    T = len(features)
    max_len = max(1, int(max_frac * T))
    for _ in range(int(rng.integers(1, max_spans + 1))):
        length = int(rng.integers(1, max_len + 1))
        start = int(rng.integers(0, max(T - length, 0) + 1))
        features[start:start + length] = 0.0
    return features


def augment_keypoints(coords, mask, cfg: dict, rng, min_len: int = 1):
    """Apply the keypoint augmentations from the `augment:` config, each with its own p."""
    def on(name):
        return name in cfg and rng.random() < cfg[name]["p"]
    if on("speed"):
        c = cfg["speed"]
        coords, mask = speed(coords, mask, rng, c["min"], c["max"], min_len)
    if on("mirror"):
        coords, mask = mirror(coords, mask)
    if on("rotate"):
        coords, mask = rotate(coords, mask, rng, cfg["rotate"]["max_deg"])
    if on("scale"):
        coords, mask = scale(coords, mask, rng, cfg["scale"]["min"], cfg["scale"]["max"])
    if on("shift"):
        coords, mask = shift(coords, mask, rng, cfg["shift"]["max"])
    if on("jitter"):
        coords, mask = jitter(coords, mask, rng, cfg["jitter"]["std"])
    if on("hand_dropout"):
        c = cfg["hand_dropout"]
        coords, mask = hand_dropout(coords, mask, rng, c["min_len"], c["max_len"], c["p_right"])
    return coords, mask


def augment_features(features, cfg: dict, rng):
    """Feature-level augmentation (time masking)."""
    if "time_mask" in cfg and rng.random() < cfg["time_mask"]["p"]:
        c = cfg["time_mask"]
        features = time_mask(features, rng, c["max_spans"], c["max_frac"])
    return features


# ------------------------------------------------------------- visual check
def _draw_skeleton(ax, coords, mask, title):
    """Draw one frame: left hand green, right hand blue, arms orange."""
    import mediapipe as mp
    for block, colour in ((LEFT, "green"), (RIGHT, "blue")):
        pts, m = coords[block], mask[block]
        for a, b in mp.solutions.hands.HAND_CONNECTIONS:
            if m[a] and m[b]:
                ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color=colour, lw=1)
    arm = [(42, 44), (44, 46), (43, 45), (45, 47), (42, 43)]
    for a, b in arm:
        if mask[a] and mask[b]:
            ax.plot([coords[a, 0], coords[b, 0]], [coords[a, 1], coords[b, 1]], color="orange", lw=2)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(2.2, -0.6)      # y grows downwards in images
    ax.set_aspect("equal"); ax.axis("off")


def save_visual_check(out_dir="results/augment_check", uid=None, seed=0):
    """Before/after pictures of every augmentation for one training sample."""
    import json
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml

    from src.data.preprocess import PreprocessConfig, clean_and_normalize, frame_features

    cfg = yaml.safe_load(open("configs/base.yaml"))
    pcfg = PreprocessConfig.from_dict(cfg["preprocess"])
    if uid is None:
        uid = json.load(open(cfg["data"]["split_file"]))["train"][0]
    d = dict(np.load(Path(cfg["data"]["keypoint_dir"]) / f"{uid}.npz"))
    coords, mask, _ = clean_and_normalize(d, pcfg)
    t = len(coords) // 2                                  # middle frame
    rng = np.random.default_rng(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    a = cfg["augment"]

    spatial = {
        "mirror": lambda: mirror(coords, mask),
        "rotate": lambda: rotate(coords, mask, rng, a["rotate"]["max_deg"]),
        "scale": lambda: scale(coords, mask, rng, a["scale"]["min"], a["scale"]["max"]),
        "shift": lambda: shift(coords, mask, rng, a["shift"]["max"]),
        "jitter": lambda: jitter(coords, mask, rng, 0.03),  # 3x stronger so it is visible
    }
    for name, fn in spatial.items():
        c2, m2 = fn()
        fig, axes = plt.subplots(1, 2, figsize=(6, 4))
        _draw_skeleton(axes[0], coords[t], mask[t], f"before (frame {t})")
        _draw_skeleton(axes[1], c2[t], m2[t], f"after {name}")
        fig.suptitle(f"{name} - {uid}", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=120); plt.close(fig)

    # Temporal augmentations: plot right-wrist x over time and which hands are present
    def timeline(name, c2, m2, feats_before=None, feats_after=None):
        fig, axes = plt.subplots(2, 1, figsize=(7, 4), sharex=False)
        axes[0].plot(coords[:, 21, 0], label=f"before ({len(coords)} frames)")
        axes[0].plot(c2[:, 21, 0], label=f"after ({len(c2)} frames)")
        axes[0].set_ylabel("right wrist x"); axes[0].legend(fontsize=7)
        if feats_after is not None:
            axes[1].plot((np.abs(feats_before).sum(1) > 0).astype(int), label="before")
            axes[1].plot((np.abs(feats_after).sum(1) > 0).astype(int) * 0.9, label="after")
            axes[1].set_ylabel("frame not blank")
        else:
            axes[1].plot(m2[:, 0] * 1.0, label="left hand present (after)")
            axes[1].plot(m2[:, 21] * 0.9, label="right hand present (after)")
            axes[1].set_ylabel("present")
        axes[1].legend(fontsize=7); axes[1].set_xlabel("frame")
        fig.suptitle(f"{name} - {uid}", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=120); plt.close(fig)

    c2, m2 = speed(coords, mask, np.random.default_rng(seed + 1), 0.7, 0.7)   # slowest end
    timeline("speed_slow_0.7", c2, m2)
    c2, m2 = speed(coords, mask, np.random.default_rng(seed + 1), 1.3, 1.3)   # fastest end
    timeline("speed_fast_1.3", c2, m2)
    c2, m2 = hand_dropout(coords, mask, rng, 10, 10, 1.0)
    timeline("hand_dropout", c2, m2)
    f0 = frame_features(coords, mask, pcfg)
    timeline("time_mask", coords, mask, f0, time_mask(f0, rng, 2, 0.1))
    print(f"saved {len(list(out.glob('*.png')))} pictures in {out} (sample {uid})")


if __name__ == "__main__":
    save_visual_check()
