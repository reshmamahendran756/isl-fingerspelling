"""Recording state machine for live fingerspelling (pure logic, no MediaPipe, testable).

Feed it one processed frame at a time (timestamp in seconds, kp (54,3) NaN = missing,
mask (54,)). It decides when a fingerspelled word starts and ends:

    IDLE --(a hand raised above its elbow for `start_frames` frames)--> RECORDING
    RECORDING --(hands down/gone for stop_lost_s, OR nearly still for still_s,
                 OR max_s reached)--> finished: returns the recorded frames -> IDLE
    Recordings shorter than min_s are dropped.

Image coordinates: y grows DOWNWARDS, so "above" means a smaller y.

segment_frames() runs the same state machine over a whole video (uploaded videos), so a
video with several fingerspelled words is cut exactly like live signing.
"""
from collections import deque

import numpy as np

L_WRIST, R_WRIST = 0, 21                 # hand landmark 0 of each hand block
P_L_SHOULDER, P_R_SHOULDER = 42, 43
P_L_ELBOW, P_R_ELBOW = 44, 45
HAND_POINTS = [0, 4, 8, 12, 16, 20]    # wrist + fingertips (offsets inside a hand block)

IDLE, RECORDING = "idle", "recording"


def raised_hands(kp: np.ndarray, mask: np.ndarray, margin: float = 0.0) -> int:
    """Number of hands (0-2) that are detected and above their own elbow.
    If the body (pose) is not found, a detected hand counts as raised."""
    n = 0
    for wrist, elbow in ((L_WRIST, P_L_ELBOW), (R_WRIST, P_R_ELBOW)):
        if not mask[wrist]:
            continue
        if not mask[elbow] or np.isnan(kp[elbow, 1]):
            n += 1
        elif kp[wrist, 1] < kp[elbow, 1] - margin:
            n += 1
    return n


def shoulder_width(kp: np.ndarray, mask: np.ndarray) -> float:
    if mask[P_L_SHOULDER] and mask[P_R_SHOULDER]:
        w = float(np.linalg.norm(kp[P_L_SHOULDER, :2] - kp[P_R_SHOULDER, :2]))
        if w > 1e-3:
            return w
    return 0.25                              # fallback: a quarter of the image width


def keypoints_from_browser(l, r, pose) -> tuple[np.ndarray, np.ndarray]:
    """Landmarks sent by the browser (app/static/browser_pose.js: MediaPipe Tasks for JS)
    -> kp (54,3) with NaN for missing + mask (54,), in the SAME layout as HolisticTracker:
    left hand 0-20, right hand 21-41, pose 11..22 at 42-53; x, y = image fractions; z = 0.
    Used ONLY for the start/stop state machine (never for recognition). A part with the
    wrong number of points counts as missing."""
    kp = np.full((54, 3), np.nan, dtype=np.float32)
    mask = np.zeros(54, dtype=np.uint8)
    for pts, start, n in ((l, 0, 21), (r, 21, 21), (pose, 42, 12)):
        if not isinstance(pts, list) or len(pts) != n:
            continue
        try:
            xy = np.array(pts, dtype=np.float32).reshape(n, 2)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(xy).all():
            continue
        kp[start:start + n, :2] = np.clip(xy, -1.0, 2.0)   # slightly outside the image is fine
        kp[start:start + n, 2] = 0.0
        mask[start:start + n] = 1
    return kp, mask


class SignSession:
    """See the module docstring. `cfg` is the `sign:` part of configs/demo.yaml."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.state = IDLE
        self.pre = deque(maxlen=int(self.cfg["start_frames"]))    # frames before the start
        self.raised_run = 0
        self.frames = []                     # (t, kp, mask) while recording
        self.last_raised_t = None
        self.start_t = None
        self.manual = False                  # started with the Record button

    def manual_start(self):
        """Backup Record button: record from the next frame until manual_stop (or max_s)."""
        self.reset()
        self.state, self.manual = RECORDING, True

    def manual_stop(self):
        """End a manual recording. Returns the recording dict like update() (or None)."""
        if self.state != RECORDING or not self.frames:
            self.reset()
            return None
        return self._finish("manual")

    def flush(self):
        """End of input (end of an uploaded video): finish a running recording.
        Returns the recording dict like update(), or None if nothing was being recorded."""
        if self.state != RECORDING or not self.frames:
            self.reset()
            return None
        return self._finish("end_of_video")

    def _wrists(self, kp, mask):
        """Wrist + 5 fingertip positions (in shoulder widths) of each detected hand, as
        {name: (6, 2)}. Fingertips are included because during fingerspelling the wrist
        can stay put while the fingers change shape."""
        sw = shoulder_width(kp, mask)
        return {name: kp[[i + j for j in HAND_POINTS], :2] / sw
                for name, i in (("l", L_WRIST), ("r", R_WRIST)) if mask[i]}

    def _is_still(self, now: float) -> bool:
        """True if, over the last still_s seconds, the wrists and fingertips of every
        visible hand stayed within still_thresh shoulder widths."""
        win = self.cfg["still_s"]
        if now - self.start_t < win + 0.3:      # give the signer a moment first
            return False
        recent = [(t, self._wrists(k, m)) for t, k, m in self.frames if t >= now - win]
        if len(recent) < 3:
            return False
        # hands must be visible in (almost) the whole window; vanishing hands are handled
        # by the hands_down rule instead
        if np.mean([len(w) > 0 for _, w in recent]) < 0.9:
            return False
        for name in ("l", "r"):
            pts = np.array([w[name] for _, w in recent if name in w])
            if len(pts) < 3:
                continue
            if np.ptp(pts, axis=0).max() > self.cfg["still_thresh"]:   # pts (N, 6, 2)
                return False
        return any(len(w) for _, w in recent)

    def update(self, t: float, kp: np.ndarray, mask: np.ndarray):
        """Process one frame. Returns None, or a finished recording dict
        {"times", "kp", "mask", "duration", "reason"} (or {"ignored": True, ...})."""
        raised = raised_hands(kp, mask, self.cfg.get("raise_margin", 0.0)) > 0
        if self.state == IDLE:
            self.pre.append((t, kp, mask))
            self.raised_run = self.raised_run + 1 if raised else 0
            if self.raised_run >= self.cfg["start_frames"]:
                self.state = RECORDING
                self.frames = list(self.pre)     # include the frames that triggered the start
                self.start_t = self.frames[0][0]
                self.last_raised_t = t
            return None

        if self.start_t is None:                 # first frame of a manual recording
            self.start_t = self.last_raised_t = t
        self.frames.append((t, kp, mask))
        if raised:
            self.last_raised_t = t
        reason = None
        if self.manual:                          # only the button (or max_s) stops it
            if t - self.start_t >= self.cfg["max_s"]:
                reason = "max_length"
        elif t - self.last_raised_t >= self.cfg["stop_lost_s"]:
            reason = "hands_down"
        elif t - self.start_t >= self.cfg["max_s"]:
            reason = "max_length"
        elif self._is_still(t):
            reason = "still"
        if reason is None:
            return None
        return self._finish(reason)

    def _finish(self, reason: str) -> dict:
        # cut the tail after the last frame with a raised hand (not for the Record button)
        frames = self.frames if self.manual else [f for f in self.frames if f[0] <= self.last_raised_t]
        self.reset()
        duration = frames[-1][0] - frames[0][0] if frames else 0.0
        if duration < self.cfg["min_s"]:
            return {"ignored": True, "duration": duration, "reason": reason}
        return {"times": np.array([f[0] for f in frames]),
                "kp": np.stack([f[1] for f in frames]),
                "mask": np.stack([f[2] for f in frames]),
                "duration": duration, "reason": reason}


def segment_frames(times: np.ndarray, kp: np.ndarray, mask: np.ndarray, cfg: dict,
                   pad_before: float = 0.0, pad_after: float = 0.0) -> list[dict]:
    """Cut a whole video into fingerspelled words with the live hands-up / hands-down logic.

    times (T,) seconds, kp (T,54,3), mask (T,54): MediaPipe on every frame.
    Returns [{"i0", "i1", "t0", "t1", "reason"}, ...]: frame index range [i0, i1) of each
    word, widened by pad_before / pad_after seconds (like the live full-rate cut).
    Recordings shorter than cfg["min_s"] are dropped (same as live).
    """
    session = SignSession(dict(cfg))
    found = []
    for t, k, m in zip(times, kp, mask):
        rec = session.update(float(t), k, m)
        if rec is not None and not rec.get("ignored"):
            found.append(rec)
    rec = session.flush()
    if rec is not None and not rec.get("ignored"):
        found.append(rec)
    out = []
    for rec in found:
        t0, t1 = float(rec["times"][0]) - pad_before, float(rec["times"][-1]) + pad_after
        i0 = int(np.searchsorted(times, t0, side="left"))
        i1 = int(np.searchsorted(times, t1, side="right"))
        out.append({"i0": i0, "i1": i1, "t0": float(times[i0]), "t1": float(times[i1 - 1]),
                    "reason": rec["reason"]})
    return out
