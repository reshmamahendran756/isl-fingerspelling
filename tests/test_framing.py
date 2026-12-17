"""Signer framing (src/framing.py): crop box maths and the crop -> full-frame mapping."""
import numpy as np

from src.framing import ISLFS_FRAMING, crop_box, uncrop_keypoints


def test_large_person_is_not_cropped():
    # ISL-FS-like frame: shoulders span ~52 % of the width -> zoom ~1 -> no crop
    W, H = 900, 1040
    assert crop_box((215, 480), (685, 480), W, H) is None


def test_small_person_gets_islfs_framing():
    W, H = 1280, 720
    ls, rs = np.array([600.0, 330.0]), np.array([680.0, 330.0])     # 80 px shoulders
    x0, y0, x1, y1 = crop_box(ls, rs, W, H)
    cw, ch = x1 - x0, y1 - y0
    assert abs(80 / cw - ISLFS_FRAMING["shoulder_frac"]) < 0.01          # shoulders ~52.6 % of crop
    assert abs(ch / cw - ISLFS_FRAMING["aspect"]) < 0.02
    assert abs((640 - x0) / cw - ISLFS_FRAMING["mid_x"]) < 0.01
    assert abs((330 - y0) / ch - ISLFS_FRAMING["mid_y"]) < 0.01


def test_box_stays_inside_the_frame():
    W, H = 1280, 720
    box = crop_box((5, 20), (85, 20), W, H)              # person in the top-left corner
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    box = crop_box((300, 300), (700, 300), W, H)         # tall box -> cut to the frame height
    assert box is not None and box[3] - box[1] <= H


def test_min_zoom_threshold():
    W, H = 1280, 720
    sw = ISLFS_FRAMING["shoulder_frac"] * W / 1.2        # zoom 1.2 < 1.25
    assert crop_box((640 - sw / 2, 360), (640 + sw / 2, 360), W, H) is None
    assert crop_box((640 - sw / 2, 360), (640 + sw / 2, 360), W, H, min_zoom=1.1) is not None


def test_uncrop_maps_back_to_full_frame_and_keeps_nan():
    box = (100, 50, 300, 290)                            # 200 x 240 crop in a 1000 x 500 frame
    kp = np.array([[[0.0, 0.0, 0.1], [1.0, 1.0, 0.0], [np.nan, np.nan, np.nan]]], np.float32)
    out = uncrop_keypoints(kp, box, 1000, 500)
    assert np.allclose(out[0, 0], [0.1, 0.1, 0.02])
    assert np.allclose(out[0, 1, :2], [0.3, 0.58])
    assert np.isnan(out[0, 2]).all()
