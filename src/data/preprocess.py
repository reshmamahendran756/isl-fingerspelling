"""Turn raw MediaPipe keypoints into model input: cleaning, normalisation, features.

Pipeline for one video (each step can be switched off in the config, for ablations):

  1. to_pixels        x*width, y*height (MediaPipe x and y are fractions of the image
                      width and height, so a circle would look like an oval otherwise)
  2. fix_hand_swaps   if a hand sits on the wrong arm, move it to the right side
  3. interpolate_gaps fill missing-hand gaps of <= max_gap frames with straight lines
  4. normalize        centre on the shoulder midpoint, divide by shoulder width
                      -> missing points become 0 and keep mask = 0
     (steps 1-4 = `clean_and_normalize`, cached on disk; augmentation happens here)
  5. frame_features   per frame: positions, velocities, two-hand features, presence flags

Point layout (54 points, see src/data/extract_keypoints.py):
  0-20 left hand, 21-41 right hand, 42-53 pose 11..22
  (42/43 shoulders, 44/45 elbows, 46/47 wrists, 48/49 pinky, 50/51 index, 52/53 thumb;
   even = signer's left, odd = signer's right)
"""
from dataclasses import asdict, dataclass

import numpy as np

LEFT, RIGHT, POSE = slice(0, 21), slice(21, 42), slice(42, 54)
L_WRIST, R_WRIST = 0, 21
P_L_SHOULDER, P_R_SHOULDER, P_L_WRIST, P_R_WRIST = 42, 43, 46, 47
FINGERTIPS = [4, 8, 12, 16, 20]                    # thumb, index, middle, ring, pinky tips
N_POINTS = 54
# Mirror image: signer's left <-> right for every point
MIRROR_INDEX = np.array(list(range(21, 42)) + list(range(0, 21))
                        + [p + 1 if p % 2 == 0 else p - 1 for p in range(42, 54)])


@dataclass
class PreprocessConfig:
    """Switches for every preprocessing step (from the `preprocess:` part of the YAML)."""
    swap_fix: bool = True
    interpolate: bool = True
    max_gap: int = 5
    normalize: bool = True
    use_z: bool = False
    two_hand_features: bool = True
    velocity: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def as_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------ cleaning steps
def to_pixels(kp: np.ndarray, width: float, height: float) -> np.ndarray:
    """(T,54,3) normalised MediaPipe coords -> pixels. z uses the width scale (MediaPipe
    defines z on roughly the same scale as x)."""
    out = kp.astype(np.float32).copy()
    out[..., 0] *= width
    out[..., 1] *= height
    out[..., 2] *= width
    return out


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-frame 2-D distance between two (T,3) point arrays (NaN if either is NaN)."""
    return np.linalg.norm(a[:, :2] - b[:, :2], axis=1)


def fix_hand_swaps(kp: np.ndarray, mask: np.ndarray):
    """Put each hand on the side of the arm it belongs to.

    Uses the pose wrists (found in every frame) as reference:
      * both hands found: compare "as labelled" (left hand -> left pose wrist, right ->
        right) with "swapped"; keep whichever pairing has the smaller total distance.
        This is the "a hand is closer to the opposite body wrist" rule, made safe for
        the case where both hands sit near the same wrist.
      * one hand found: if it is closer to the opposite pose wrist, move it there.
    Returns (kp, mask, number_of_frames_changed).
    """
    kp, mask = kp.copy(), mask.copy()
    has_l, has_r = mask[:, L_WRIST] == 1, mask[:, R_WRIST] == 1
    has_pose = (mask[:, P_L_WRIST] == 1) & (mask[:, P_R_WRIST] == 1)
    l_to_pl = _dist(kp[:, L_WRIST], kp[:, P_L_WRIST])
    l_to_pr = _dist(kp[:, L_WRIST], kp[:, P_R_WRIST])
    r_to_pr = _dist(kp[:, R_WRIST], kp[:, P_R_WRIST])
    r_to_pl = _dist(kp[:, R_WRIST], kp[:, P_L_WRIST])

    both = has_l & has_r & has_pose & (l_to_pr + r_to_pl < l_to_pl + r_to_pr)
    only_l = has_l & ~has_r & has_pose & (l_to_pr < l_to_pl)
    only_r = has_r & ~has_l & has_pose & (r_to_pl < r_to_pr)
    swap = both | only_l | only_r
    # Swapping the two 21-point blocks handles all three cases (a missing hand is NaN/0)
    left_kp, left_mask = kp[swap, LEFT].copy(), mask[swap, LEFT].copy()
    kp[swap, LEFT], mask[swap, LEFT] = kp[swap, RIGHT], mask[swap, RIGHT]
    kp[swap, RIGHT], mask[swap, RIGHT] = left_kp, left_mask
    return kp, mask, int(swap.sum())


def interpolate_gaps(kp: np.ndarray, mask: np.ndarray, max_gap: int):
    """Fill gaps of <= max_gap missing frames *inside* a video, per hand, with straight
    lines between the last frame before and the first frame after the gap.
    Gaps at the very start or end (no frame on one side) and longer gaps stay missing.
    Returns (kp, mask, number_of_hand_frames_filled)."""
    kp, mask = kp.copy(), mask.copy()
    T, filled = len(kp), 0
    for block, wrist in ((LEFT, L_WRIST), (RIGHT, R_WRIST)):
        present = mask[:, wrist] == 1
        t = 0
        while t < T:
            if present[t]:
                t += 1
                continue
            start = t                                  # first missing frame
            while t < T and not present[t]:
                t += 1
            end = t                                    # first present frame after the gap
            if start > 0 and end < T and end - start <= max_gap:
                a, b = kp[start - 1, block], kp[end, block]
                for i, ti in enumerate(range(start, end), start=1):
                    w = i / (end - start + 1)          # fraction of the way from a to b
                    kp[ti, block] = (1 - w) * a + w * b
                mask[start:end, block] = 1
                filled += end - start
    return kp, mask, filled


def normalize(kp: np.ndarray, mask: np.ndarray):
    """Centre on the shoulder midpoint and divide by shoulder width (one value each per
    video: the median over frames, which is steadier than the jittery per-frame values).
    Returns (normalised kp, centre (3,), scale)."""
    mid = (kp[:, P_L_SHOULDER] + kp[:, P_R_SHOULDER]) / 2
    width = _dist(kp[:, P_L_SHOULDER], kp[:, P_R_SHOULDER])
    ok = (mask[:, P_L_SHOULDER] == 1) & (mask[:, P_R_SHOULDER] == 1) & (width > 0)
    if ok.any():
        centre = np.median(mid[ok], axis=0)
        scale = float(np.median(width[ok]))
    else:                                              # no body found: use all visible points
        pts = kp[mask == 1]
        centre = pts.mean(axis=0) if len(pts) else np.zeros(3, np.float32)
        scale = float(np.ptp(pts[:, 0])) if len(pts) > 1 else 1.0
        scale = scale or 1.0
    centre[2] = 0.0                                    # z is already relative; only rescale it
    return (kp - centre) / scale, centre, scale


def clean_and_normalize(d: dict, cfg: PreprocessConfig):
    """Steps 1-4 for one video (a dict loaded from the .npz file).

    Returns coords (T,54,D) float32 (D = 3 with z, else 2; missing points = 0),
    mask (T,54) uint8, and a stats dict (frames changed by each step)."""
    mask = d["mask"].astype(np.uint8)
    kp = to_pixels(d["kp"], float(d["width"]), float(d["height"]))
    stats = {"frames": len(kp), "swap_fixed": 0, "interpolated": 0,
             "hand_frames_missing_before": int((mask[:, L_WRIST] == 0).sum() + (mask[:, R_WRIST] == 0).sum())}
    if cfg.swap_fix:
        kp, mask, stats["swap_fixed"] = fix_hand_swaps(kp, mask)
    if cfg.interpolate:
        kp, mask, stats["interpolated"] = interpolate_gaps(kp, mask, cfg.max_gap)
    if cfg.normalize:
        kp, _, _ = normalize(kp, mask)
    else:                     # ablation "no normalisation": raw MediaPipe 0..1 coordinates
        kp = kp / np.array([d["width"], d["height"], d["width"]], dtype=np.float32)
    coords = kp if cfg.use_z else kp[..., :2]
    coords = np.where(mask[..., None] == 1, coords, 0.0).astype(np.float32)   # missing -> 0
    return coords, mask, stats


# ------------------------------------------------------------------ features
def feature_dim(cfg: PreprocessConfig) -> int:
    """Length of the per-frame feature vector for this config."""
    D = 3 if cfg.use_z else 2
    n = N_POINTS * D                      # positions
    if cfg.velocity:
        n += N_POINTS * D                 # velocities
    if cfg.two_hand_features:
        n += 1 + 1 + 25 + 10              # hand wrist dist, pose wrist dist, tip-tip, tip-to-hand
    return n + 2                          # left / right hand present flags


def frame_features(coords: np.ndarray, mask: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Per-frame feature vectors (T, feature_dim(cfg)) from cleaned coordinates.

    positions        54 points x D
    velocity         54 points x D: change since the previous frame (0 if either frame is missing)
    two-hand (37)    hand wrist-to-wrist distance (0 if a hand is missing)
                     pose wrist-to-wrist distance (back-up: the pose is always found)
                     25 fingertip-to-fingertip distances (5 left tips x 5 right tips)
                     10 fingertip-to-other-hand distances (each tip to the nearest point
                        of the other hand)
    flags (2)        left hand present, right hand present
    """
    T = len(coords)
    m = mask.astype(bool)
    parts = [coords.reshape(T, -1)]
    if cfg.velocity:
        vel = np.zeros_like(coords)
        both = m[1:] & m[:-1]
        vel[1:] = np.where(both[..., None], coords[1:] - coords[:-1], 0.0)
        parts.append(vel.reshape(T, -1))
    has_l, has_r = m[:, L_WRIST], m[:, R_WRIST]
    if cfg.two_hand_features:
        two = has_l & has_r
        left, right = coords[:, LEFT], coords[:, RIGHT]
        wrist = np.linalg.norm(left[:, 0] - right[:, 0], axis=-1) * two
        pose_ok = m[:, P_L_WRIST] & m[:, P_R_WRIST]
        pose_wrist = np.linalg.norm(coords[:, P_L_WRIST] - coords[:, P_R_WRIST], axis=-1) * pose_ok
        lt, rt = left[:, FINGERTIPS], right[:, FINGERTIPS]                     # (T,5,D)
        tip_tip = np.linalg.norm(lt[:, :, None] - rt[:, None], axis=-1)          # (T,5,5)
        l_to_r = np.linalg.norm(lt[:, :, None] - right[:, None], axis=-1).min(-1)  # (T,5)
        r_to_l = np.linalg.norm(rt[:, :, None] - left[:, None], axis=-1).min(-1)   # (T,5)
        pair = np.concatenate([tip_tip.reshape(T, 25), l_to_r, r_to_l], axis=1) * two[:, None]
        parts += [wrist[:, None], pose_wrist[:, None], pair]
    parts.append(np.stack([has_l, has_r], axis=1).astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)
