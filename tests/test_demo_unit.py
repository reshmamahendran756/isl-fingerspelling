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


# ------------------------------------------------------------------ 2026-12-17 additions
def test_vocab_parse_match_and_save(tmp_path):
    from app.vocab import load_vocab, match_vocab, parse_vocab, save_vocab
    words = parse_vocab("# comment line\nBat\n cat , Ram\n\nbat\nPani  ki tanki\nx" * 1 + "\n" + "y" * 50)
    assert words == ["bat", "cat", "ram", "pani ki tanki", "x"]       # cleaned, no dupes, too long dropped
    # a less likely beam candidate that IS a list word beats a closer-looking top guess
    assert match_vocab([("bal", -0.1), ("bat", -2.0)], ["bat", "cat"]) == \
        {"word": "bat", "distance": 0, "candidate": "bat", "rank": 1}
    assert match_vocab([("rwnda", -0.1)], ["rwanda", "india"])["word"] == "rwanda"
    assert match_vocab([], ["bat"]) is None and match_vocab([("bat", 0)], []) is None
    save_vocab(tmp_path / "v.txt", ["bat", "cat"])
    assert load_vocab(tmp_path / "v.txt") == ["bat", "cat"]


def test_beam_nbest_matches_best_and_is_sorted():
    from src.utils.metrics import beam_search_decode, beam_search_nbest
    rng = np.random.default_rng(0)
    for _ in range(5):
        lp = np.log(rng.dirichlet(np.ones(6), size=12))
        nb = beam_search_nbest(lp, beam_width=8, n=5)
        assert nb[0][0] == beam_search_decode(lp, beam_width=8)
        assert len(nb) <= 5 and all(a[1] >= b[1] for a, b in zip(nb, nb[1:]))


def test_segment_frames_finds_two_words_and_flushes():
    from app.sign_session import segment_frames
    cfg = dict(CFG["sign"])
    seq = [(False, False)] * 10 + [(True, True)] * 40 + [(False, False)] * 30 \
        + [(True, True)] * 30                                        # 2nd word runs to the end
    fps = 30.0
    frames = [body_frame(up, i * 0.7 if mv else 0.0) for i, (up, mv) in enumerate(seq)]
    times = np.arange(len(seq)) / fps
    kp = np.stack([f[0] for f in frames]); mask = np.stack([f[1] for f in frames])
    segs = segment_frames(times, kp, mask, cfg)
    assert [s["reason"] for s in segs] == ["hands_down", "end_of_video"]
    assert segs[0]["i0"] <= 10 + cfg["start_frames"] and segs[1]["i1"] == len(seq)
    padded = segment_frames(times, kp, mask, cfg, 0.3, 0.3)
    assert padded[0]["i0"] < segs[0]["i0"] and padded[0]["i1"] > segs[0]["i1"] and padded[0]["t0"] >= 0


def test_extract_parallel_same_frames_as_one_tracker(tmp_path):
    """Black test video (no data needed): the parallel extractor returns the same frame
    times as one tracker, and refuses a video longer than max_s."""
    import cv2
    from src.infer import VideoTooLong, extract_parallel, extract_timed
    path = tmp_path / "black.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for _ in range(45):
        w.write(np.zeros((120, 160, 3), np.uint8))
    w.release()
    a = extract_timed(str(path))
    b = extract_parallel(str(path), workers=3)
    assert len(a[0]) == 45 and np.allclose(a[0], b[0]) and (b[2] == 0).all()   # no hands found
    part = extract_parallel(str(path), t_range=(0.5, 1.0), workers=2)
    assert part[0].min() >= 0.5 and part[0].max() <= 1.0
    with pytest.raises(VideoTooLong):
        extract_parallel(str(path), workers=2, max_s=0.5)     # 1.5 s > 0.5 s + 0.5 s tolerance


# ------------------------------------------------------------------ browser overlay (2026-12-17)
def _as_browser(kp, mask):
    """A frame in the browser's message format (l, r, pose lists of [x, y] or None)."""
    def part(s, n):
        return None if not mask[s] else kp[s:s + n, :2].round(3).tolist()
    return part(0, 21), part(21, 21), part(42, 12)


def test_keypoints_from_browser_layout_and_bad_input():
    from app.sign_session import keypoints_from_browser
    kp, mask = body_frame(True, 0.3)
    kp2, mask2 = keypoints_from_browser(*_as_browser(kp, mask))
    assert (mask2 == mask).all()
    assert np.allclose(kp2[mask2 == 1, :2], kp[mask == 1, :2], atol=1e-3)
    # wrong lengths, non-numbers, NaN: that part counts as missing (no crash)
    for bad in ([[0.1, 0.2]] * 20, "x", [[0.1, None]] * 21, [[float("nan"), 0.1]] * 21):
        k, m = keypoints_from_browser(bad, None, None)
        assert m.sum() == 0 and np.isnan(k).all()


def test_browser_landmarks_drive_the_same_state_machine():
    """The start/stop decisions are the same whether the frames come from the server's
    Holistic or from the browser's landmarks (same layout)."""
    from app.sign_session import keypoints_from_browser
    seq = [(False, False)] * 10 + [(True, True)] * 40 + [(False, False)] * 30
    a, b = SignSession(CFG["sign"]), SignSession(CFG["sign"])
    ra, rb = [], []
    for i, (up, moving) in enumerate(seq):
        kp, m = body_frame(up, phase=i * 0.7 if moving else 0.0)
        ra.append(a.update(i / 20, kp, m))
        rb.append(b.update(i / 20, *keypoints_from_browser(*_as_browser(kp, m))))
    done_a = [r for r in ra if r is not None]
    done_b = [r for r in rb if r is not None]
    assert len(done_a) == len(done_b) == 1
    assert done_a[0]["reason"] == done_b[0]["reason"] == "hands_down"
    assert np.allclose(done_a[0]["times"], done_b[0]["times"])


def test_server_sends_csp_and_mediapipe_mime_types():
    """connect-src 'self' blocks the MediaPipe JS usage logger (offline, private); .mjs/.wasm
    must have the right MIME types or the browser refuses / slows down loading them."""
    import mimetypes
    from fastapi.testclient import TestClient
    from app.server import CSP, app
    assert CSP == "connect-src 'self'"
    r = TestClient(app).get("/static/browser_pose.js")      # no `with`: models are not loaded
    assert r.status_code == 200 and r.headers["content-security-policy"] == CSP
    assert mimetypes.guess_type("x.wasm")[0] == "application/wasm"
    assert mimetypes.guess_type("x.mjs")[0] == "text/javascript"


def test_browser_overlay_config():
    assert CFG["sign"]["browser_overlay"] is True and CFG["sign"]["browser_kp_fps"] == 20
    sums = Path("app/static/vendor/mediapipe/SHA256SUMS").read_text()
    for f in ("vision_bundle.mjs", "wasm/vision_wasm_internal.wasm", "hand_landmarker.task",
              "pose_landmarker_lite.task", "LICENSE"):
        assert f in sums
