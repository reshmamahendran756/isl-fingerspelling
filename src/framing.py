"""Signer framing: crop a video to the signer's upper body, framed like ISL-FS, before Holistic.

Why
    ISL-FS videos show the signer large: the shoulders span about half the frame width.
    A webcam shows a person further away, so the hands are small in the image and MediaPipe
    finds / tracks them worse. The model itself does not care about the size (keypoints are
    normalised by the shoulders), only MediaPipe does.

What
    1. MediaPipe Pose on a few frames (default 5, spread over the clip): median shoulder
       positions. No person found -> no crop.
    2. One crop box for the WHOLE clip (stable: no zooming in and out while signing), sized
       and placed so the shoulders look like in ISL-FS (ISLFS_FRAMING, measured on the 994
       standard-split train videos by tools/eval_framing.py --measure):
         shoulder width = 52.6 % of the crop width, shoulder midpoint at x 0.504, y 0.46,
         crop height = 1.18 x crop width (ISL-FS videos are a bit taller than wide).
       The box is shifted / clipped to stay inside the frame.
    3. Only if it zooms in by at least `min_zoom` (default 1.25x); otherwise the person is
       already large enough and the full frame is used (ISL-FS-like clips stay untouched).
    Holistic then runs on the cropped frames; keypoints are mapped back to FULL-frame
    coordinates (uncrop_keypoints), so overlays and everything downstream are unchanged.

Switch: configs/demo.yaml -> sign.framing (on since 2026-12-18 with min_zoom 3.0: it helped on
ISL-FS validation for a far-away signer and changed nothing at desk distance; results/framing/).
"""
import threading

import numpy as np

ISLFS_FRAMING = {"shoulder_frac": 0.526, "mid_x": 0.504, "mid_y": 0.46, "aspect": 1.18}
L_SHOULDER, R_SHOULDER = 11, 12          # MediaPipe Pose landmark ids


def crop_box(ls_px, rs_px, W: int, H: int, min_zoom: float = 1.25, framing=ISLFS_FRAMING):
    """Shoulder positions (pixels) + frame size -> (x0, y0, x1, y1) crop in pixels, or None
    when the crop would zoom in less than min_zoom (person already large)."""
    ls, rs = np.asarray(ls_px, float), np.asarray(rs_px, float)
    sw = float(np.linalg.norm(ls - rs))
    if sw < 4:                                         # not a usable detection
        return None
    cw = sw / framing["shoulder_frac"]
    ch = cw * framing["aspect"]
    if W / cw < min_zoom:                              # zoom = how much bigger the person gets
        return None
    cw, ch = min(cw, W), min(ch, H)                    # a box taller than the frame is cut
    mid = (ls + rs) / 2
    x0 = float(np.clip(mid[0] - framing["mid_x"] * cw, 0, W - cw))
    y0 = float(np.clip(mid[1] - framing["mid_y"] * ch, 0, H - ch))
    return (int(round(x0)), int(round(y0)), int(round(x0 + cw)), int(round(y0 + ch)))


class ShoulderFinder:
    """MediaPipe Pose (image mode) -> shoulder pixels of the most visible person."""

    def __init__(self, model_complexity: int = 1, min_visibility: float = 0.5):
        import mediapipe as mp
        self.pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=model_complexity)
        self.min_vis = min_visibility

    def __call__(self, frame_bgr: np.ndarray):
        import cv2
        r = self.pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if r.pose_landmarks is None:
            return None
        lm = r.pose_landmarks.landmark
        a, b = lm[L_SHOULDER], lm[R_SHOULDER]
        if min(a.visibility, b.visibility) < self.min_vis:
            return None
        H, W = frame_bgr.shape[:2]
        return np.array([a.x * W, a.y * H]), np.array([b.x * W, b.y * H])

    def close(self):
        self.pose.close()


_shared = {"finder": None, "lock": threading.Lock()}


def signer_box(frames, min_zoom: float = 1.25):
    """A few BGR frames of one clip -> one crop box (median shoulders) or None.
    One Pose model is kept for the whole process (loading it takes ~0.5 s); a lock makes
    it safe to call from several threads."""
    if not frames:
        return None
    with _shared["lock"]:
        if _shared["finder"] is None:
            _shared["finder"] = ShoulderFinder()
        found = [s for s in (_shared["finder"](f) for f in frames) if s is not None]
    if not found:
        return None
    ls = np.median([s[0] for s in found], axis=0)
    rs = np.median([s[1] for s in found], axis=0)
    H, W = frames[0].shape[:2]
    return crop_box(ls, rs, W, H, min_zoom)


def sample_frames(path: str, t_range=None, n: int = 5) -> list:
    """n frames spread evenly over the time range (or the whole file)."""
    import cv2
    from src.infer import video_info
    if t_range is None:
        fps, total = video_info(path)
        t_range = (0.0, total / fps if total else 3.0)
    t0, t1 = t_range
    targets = list(np.linspace(t0, t1, n + 2)[1:-1])
    cap = cv2.VideoCapture(str(path))
    out, last_t, i = [], -1.0, 0
    try:
        while targets:
            if not cap.grab():                         # grab = no colour conversion (faster)
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not t > last_t:
                t = last_t + 1 / 30.0 if i else 0.0
            last_t, i = t, i + 1
            if t >= targets[0]:
                ok, frame = cap.retrieve()
                if ok:
                    out.append(frame)
                targets.pop(0)
    finally:
        cap.release()
    return out


def find_signer_box(path: str, t_range=None, n: int = 5, min_zoom: float = 1.25):
    """Crop box for a video file (or a time range of it), or None (= use the full frame)."""
    return signer_box(sample_frames(path, t_range, n), min_zoom)


def crop_frame(frame: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return frame[y0:y1, x0:x1]


def uncrop_keypoints(kp: np.ndarray, box, W: int, H: int) -> np.ndarray:
    """Keypoints in crop coordinates (x, y in [0, 1] of the crop) -> full-frame coordinates.
    z is MediaPipe's depth in units of the image width, so it is rescaled like x."""
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    out = kp.copy()
    out[..., 0] = (x0 + kp[..., 0] * cw) / W
    out[..., 1] = (y0 + kp[..., 1] * ch) / H
    out[..., 2] = kp[..., 2] * cw / W
    return out
