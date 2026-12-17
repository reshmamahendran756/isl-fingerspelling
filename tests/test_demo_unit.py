"""Fast unit tests for the demo app (no browser, no webcam).

    python -m pytest tests/test_demo_unit.py -q
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

from app.sign_session import SignSession
from app.speech import EnergyVAD, PhraseSegmenter
from src.infer import resample_to_fps

CFG = yaml.safe_load(open("configs/demo.yaml"))


def body_frame(hands_up: bool, phase: float = 0.0) -> tuple:
    """A synthetic frame: shoulders at y=0.5, elbows at y=0.7, hands at y=0.4 (raised)
    or missing. `phase` moves the fingertips so the hands are not 'still'."""
    kp = np.full((54, 3), np.nan, np.float32)
    mask = np.zeros(54, np.uint8)
    kp[42:54] = 0.5
    kp[42, :2], kp[43, :2] = (0.6, 0.5), (0.4, 0.5)       # shoulders
    kp[44, :2], kp[45, :2] = (0.65, 0.7), (0.35, 0.7)     # elbows
    mask[42:54] = 1
    if hands_up:
        for start, x in ((0, 0.55), (21, 0.45)):
            pts = np.zeros((21, 3), np.float32)
            pts[:, 0] = x + 0.05 * np.sin(phase + np.arange(21))
            pts[:, 1] = 0.4 + 0.05 * np.cos(phase + np.arange(21))
            kp[start:start + 21] = pts
            mask[start:start + 21] = 1
    return kp, mask


def run(session, seq, fps=20.0):
    out = []
    for i, (up, moving) in enumerate(seq):
        kp, m = body_frame(up, phase=i * 0.7 if moving else 0.0)
        r = session.update(i / fps, kp, m)
        if r is not None:
            out.append(r)
    return out


def test_word_then_hands_down():
    s = SignSession(CFG["sign"])
    res = run(s, [(False, False)] * 10 + [(True, True)] * 40 + [(False, False)] * 30)
    assert len(res) == 1 and not res[0].get("ignored")
    assert res[0]["reason"] == "hands_down"
    assert 1.8 <= res[0]["duration"] <= 2.1          # 40 frames at 20 fps, tail cut off
    assert s.state == "idle"


def test_short_raise_is_ignored():
    s = SignSession(CFG["sign"])
    res = run(s, [(True, True)] * 8 + [(False, False)] * 30)
    assert len(res) == 1 and res[0]["ignored"]


def test_still_hands_stop_recording():
    s = SignSession(CFG["sign"])
    res = run(s, [(True, True)] * 30 + [(True, False)] * 40)
    assert res and res[0]["reason"] == "still"


def test_max_length():
    s = SignSession(CFG["sign"])
    res = run(s, [(True, True)] * int(20 * (CFG["sign"]["max_s"] + 1)))
    assert res and res[0]["reason"] == "max_length"


def test_resample_keeps_missing_points():
    times = np.array([0.0, 0.05, 0.12, 0.2, 0.31])
    kp = np.random.rand(5, 54, 3).astype(np.float32)
    mask = np.ones((5, 54), np.uint8)
    mask[2, :21] = 0
    kp[2, :21] = np.nan
    out, m = resample_to_fps(times, kp, mask, 30.0)
    assert len(out) == len(np.arange(0, 0.31 + 1e-9, 1 / 30))
    assert np.isnan(out[m == 0]).all() and not np.isnan(out[m == 1]).any()
    assert np.allclose(out[0], kp[0])


def test_phrase_segmenter_energy():
    cfg = dict(CFG["speech"])
    seg = PhraseSegmenter(cfg, EnergyVAD(0.05))
    sr = 16000
    t = np.arange(int(sr * 1.0)) / sr
    audio = np.concatenate([np.zeros(sr // 2), 0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(sr)])
    events = []
    for i in range(0, len(audio), 1600):
        events += [k for k, _ in seg.push(audio[i:i + 1600].astype(np.float32))]
    assert events[0] == "start" and "final" in events


@pytest.mark.data
def test_recognizer_on_saved_keypoints():
    """The demo model reads the same keypoint layout as training (if files exist)."""
    import json
    npz = Path("data/keypoints/isl_fs")
    if not Path("models/demo_model.pt").exists() or not npz.exists():
        pytest.skip("model or keypoints not available")
    from src.infer import Recognizer
    rec = Recognizer("models/demo_model.pt", "models/demo_config.yaml")
    uid = json.load(open("data/splits/standard.json"))["test"][0]
    d = np.load(npz / f"{uid}.npz")
    r = rec.recognize(d["kp"], d["mask"], float(d["width"]), float(d["height"]))
    assert isinstance(r["text"], str) and 0 <= r["confidence"] <= 1 and r["frames"] == len(d["kp"])


def test_manual_record_button():
    s = SignSession(CFG["sign"])
    s.manual_start()
    for i in range(30):                                  # hands down the whole time
        kp, m = body_frame(False)
        assert s.update(i / 20, kp, m) is None
    r = s.manual_stop()
    assert r and r["reason"] == "manual" and len(r["kp"]) == 30


def test_push_to_talk():
    cfg = dict(CFG["speech"])
    seg = PhraseSegmenter(cfg, EnergyVAD(10.0))          # VAD that never fires
    assert seg.ptt(True)[0][0] == "start"
    for _ in range(10):
        seg.push(np.zeros(1600, np.float32))
    ev = seg.ptt(False)
    assert ev[0][0] == "final" and abs(len(ev[0][1]) - 16000) <= 480     # 1 s of audio kept


def test_name_suggestions():
    from app.names import suggest
    names = ["mumbai", "rahul sharma", "rahul", "sharma", "delhi"]
    assert suggest("mumbal", names)["suggestion"] == "mumbai"
    assert suggest("rahol sharma", names)["suggestion"] == "rahul sharma"
    assert suggest("delhi", names) is None                 # already correct
    assert suggest("xyzxyzxyz", names) is None             # nothing close
