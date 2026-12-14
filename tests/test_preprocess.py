"""Unit tests for preprocessing and augmentation on small hand-made examples."""
import numpy as np
import pytest

from src.data.augment import mirror, speed
from src.data.preprocess import (L_WRIST, LEFT, P_L_WRIST, P_R_WRIST, R_WRIST, RIGHT,
                                 PreprocessConfig, clean_and_normalize, feature_dim,
                                 fix_hand_swaps, frame_features, interpolate_gaps)


def toy_video(T=10):
    """Signer facing the camera: their LEFT arm is on the RIGHT of the image (larger x).
    Pixel coordinates; shoulders 200 px apart."""
    kp = np.full((T, 54, 3), np.nan, dtype=np.float32)
    mask = np.zeros((T, 54), dtype=np.uint8)
    kp[:, 42] = [600, 400, 0]; kp[:, 43] = [400, 400, 0]          # L / R shoulder
    kp[:, 44] = [650, 550, 0]; kp[:, 45] = [350, 550, 0]          # elbows
    kp[:, 46] = [600, 650, 0]; kp[:, 47] = [400, 650, 0]          # L / R pose wrist
    kp[:, 48:54] = kp[:, [46, 47] * 3]                            # rough hand points at the wrists
    mask[:, 42:54] = 1
    kp[:, LEFT] = np.array([600, 640, 0]) + np.arange(21)[:, None] * [1, -2, 0]
    kp[:, RIGHT] = np.array([400, 640, 0]) + np.arange(21)[:, None] * [-1, -2, 0]
    mask[:, 0:42] = 1
    return kp, mask


def test_swap_fix_both_hands_swapped():
    kp, mask = toy_video()
    kp[3, LEFT], kp[3, RIGHT] = kp[3, RIGHT].copy(), kp[3, LEFT].copy()   # MediaPipe mix-up
    fixed, m, n = fix_hand_swaps(kp, mask)
    assert n == 1
    assert np.allclose(fixed[3, L_WRIST], kp[0, L_WRIST])              # back on the left
    assert np.allclose(fixed[3, R_WRIST], kp[0, R_WRIST])


def test_swap_fix_single_hand_on_wrong_side():
    kp, mask = toy_video()
    kp[5, LEFT] = kp[5, RIGHT]; kp[5, RIGHT] = np.nan                    # only the right hand, labelled "left"
    mask[5, RIGHT] = 0
    fixed, m, n = fix_hand_swaps(kp, mask)
    assert n == 1
    assert m[5, L_WRIST] == 0 and m[5, R_WRIST] == 1                     # moved to the right block
    assert np.allclose(fixed[5, R_WRIST], kp[0, R_WRIST])


def test_swap_fix_leaves_correct_frames_alone():
    kp, mask = toy_video()
    fixed, m, n = fix_hand_swaps(kp, mask)
    assert n == 0 and np.allclose(fixed, kp, equal_nan=True)


def test_interpolation_fills_short_inner_gaps_only():
    kp, mask = toy_video(T=20)
    kp[:, RIGHT, 0] += np.arange(20)[:, None]                           # right hand moves in x
    for t in (3, 4, 5):                                                  # gap of 3 -> filled
        mask[t, RIGHT] = 0; kp[t, RIGHT] = np.nan
    for t in range(9, 16):                                               # gap of 7 -> stays
        mask[t, RIGHT] = 0; kp[t, RIGHT] = np.nan
    mask[19, LEFT] = 0; kp[19, LEFT] = np.nan                            # gap at the end -> stays
    out, m, filled = interpolate_gaps(kp, mask, max_gap=5)
    assert filled == 3
    assert m[3:6, R_WRIST].all() and not m[9:16, R_WRIST].any() and m[19, L_WRIST] == 0
    # a straight line between frame 2 and frame 6: x grows by 1 per frame
    assert np.allclose(out[3:6, R_WRIST, 0], kp[2, R_WRIST, 0] + np.array([1, 2, 3]))


def test_normalised_shoulders_and_missing_zero():
    kp, mask = toy_video()
    mask[2, RIGHT] = 0; kp[2, RIGHT] = np.nan
    d = {"kp": kp / [1000, 1000, 1000], "mask": mask, "width": 1000, "height": 1000}
    coords, m, stats = clean_and_normalize(d, PreprocessConfig(interpolate=False))
    assert np.allclose(coords[:, 42], [0.5, 0]) and np.allclose(coords[:, 43], [-0.5, 0])  # 1 shoulder width apart
    assert (coords[2, RIGHT] == 0).all() and not np.isnan(coords).any()


def test_feature_dim_and_two_hand_features():
    kp, mask = toy_video()
    d = {"kp": kp / 1000, "mask": mask, "width": 1000, "height": 1000}
    for cfg in (PreprocessConfig(), PreprocessConfig(velocity=False, two_hand_features=False),
                PreprocessConfig(use_z=True)):
        coords, m, _ = clean_and_normalize(d, cfg)
        f = frame_features(coords, m, cfg)
        assert f.shape == (10, feature_dim(cfg)) and np.isfinite(f).all()
    cfg = PreprocessConfig()
    coords, m, _ = clean_and_normalize(d, cfg)
    f = frame_features(coords, m, cfg)
    # wrist-to-wrist distance: hands 200 px apart = 1 shoulder width
    assert f[0, 216] == pytest.approx(1.0)                              # first two-hand feature


def test_mirror_twice_is_identity_and_swaps_hands():
    kp, mask = toy_video()
    d = {"kp": kp / 1000, "mask": mask, "width": 1000, "height": 1000}
    coords, m, _ = clean_and_normalize(d, PreprocessConfig())
    c1, m1 = mirror(coords, m)
    assert np.allclose(c1[:, L_WRIST, 0], -coords[:, R_WRIST, 0])       # left now = mirrored right
    assert np.allclose(c1[:, P_L_WRIST, 0], -coords[:, P_R_WRIST, 0])
    c2, m2 = mirror(c1, m1)
    assert np.allclose(c2, coords) and (m2 == m).all()


def test_speed_keeps_min_length():
    kp, mask = toy_video(T=30)
    d = {"kp": kp / 1000, "mask": mask, "width": 1000, "height": 1000}
    coords, m, _ = clean_and_normalize(d, PreprocessConfig())
    rng = np.random.default_rng(0)
    c, mm = speed(coords, m, rng, 1.3, 1.3, min_len=28)
    assert len(c) == 28                                                   # 30/1.3=23 -> raised to 28
    c, mm = speed(coords, m, rng, 0.7, 0.7)
    assert len(c) == round(30 / 0.7) and c.shape[1:] == coords.shape[1:]
