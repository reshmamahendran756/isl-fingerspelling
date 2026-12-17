"""Fast unit tests for the alphabet page's example choice (app/alphabet.py). No data needed."""
import numpy as np

from app.alphabet import hand_motion, pick_instance


def c(uid, n, both, train=True, motion=0.0):
    return {"uid": uid, "n_frames": n, "both_frac": both, "train": train, "motion": motion}


def test_prefers_both_hands():
    best = pick_instance([c("a", 8, 0.5), c("b", 8, 1.0), c("c", 8, 0.9)])
    assert best["uid"] == "b"


def test_prefers_train_split():
    best = pick_instance([c("test", 8, 1.0, train=False), c("train", 8, 0.8, train=True)])
    assert best["uid"] == "train"


def test_falls_back_to_other_splits():
    assert pick_instance([c("x", 8, 1.0, train=False)])["uid"] == "x"


def test_typical_length_and_min_frames():
    # 30 frames is far above the median (8): not typical; 2 frames is too short
    cands = [c("long", 30, 1.0), c("short", 2, 1.0), c("ok", 8, 0.7), c("ok2", 9, 0.7), c("ok3", 7, 0.7)]
    assert pick_instance(cands)["uid"].startswith("ok")
    assert pick_instance([c("short", 2, 1.0)]) is None
    assert pick_instance([]) is None


def test_ties_go_to_steadiest_then_median_length():
    best = pick_instance([c("moving", 8, 1.0, motion=0.05), c("steady", 8, 1.0, motion=0.01)])
    assert best["uid"] == "steady"
    best = pick_instance([c("far", 6, 1.0), c("near", 8, 1.0), c("near2", 8, 1.0), c("x", 10, 1.0)])
    assert best["uid"] == "near" and best["median_frames"] == 8


def test_hand_motion():
    kp = np.zeros((3, 54, 3), np.float32)
    mask = np.ones((3, 54), np.uint8)
    kp[:, 42, 0], kp[:, 43, 0] = 0.6, 0.4                  # shoulder width 0.2
    assert hand_motion(kp, mask) == 0.0                   # nothing moves
    kp[1:, :42, 0] += 0.02                                # hands move 0.02 once (0.1 shoulder widths)
    assert abs(hand_motion(kp, mask) - 0.05) < 1e-6       # mean over the 2 steps
    assert hand_motion(kp[:1], mask[:1]) == float("inf")  # one frame: cannot measure
