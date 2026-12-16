"""Inference for the demo: keypoints -> text (+ confidence).

Everything here REUSES the training code, so the demo sees exactly what the model saw:
  - the same 54 MediaPipe Holistic points  (src/data/extract_keypoints.py)
  - the same cleaning / normalisation      (src/data/preprocess.clean_and_normalize)
  - the same per-frame features            (src/data/preprocess.frame_features)
  - the same CTC decoders                  (src/utils/metrics: greedy + beam search)

Main entry points:
    rec = Recognizer("models/demo_model.pt", "models/demo_config.yaml")
    result = rec.recognize(kp, mask, width, height)   # kp (T,54,3) NaN = missing
    result["text"], result["confidence"]

    HolisticTracker: one MediaPipe Holistic instance, frame (BGR) -> (kp (54,3), mask (54,))
    resample_to_fps: frames with arbitrary timestamps -> a regular 30 fps sequence

Run this file to test the model on test-set videos (real MediaPipe extraction from the mp4):
    python -m src.infer --n 10           # -> results/demo_infer/test_videos.csv
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.extract_keypoints import LEFT, N_POINTS, POSE, POSE_IDS, RIGHT, extract_video, landmarks_to_array
from src.data.preprocess import PreprocessConfig, clean_and_normalize, frame_features
from src.data.text import BLANK, ID_TO_CHAR, NUM_CLASSES, clean_text, decode
from src.models import build_model
from src.utils.metrics import beam_search_decode, cer, greedy_decode

# Same MediaPipe settings as the training data (see extract_keypoints.extract_video)
MODEL_COMPLEXITY = 1
TRAIN_FPS = 30.0        # ISL-FS videos are 29.97 fps


class HolisticTracker:
    """MediaPipe Holistic in video (tracking) mode, same settings as training extraction.
    Not thread-safe: use one instance per thread."""

    def __init__(self, model_complexity: int = MODEL_COMPLEXITY):
        import mediapipe as mp
        self.holistic = mp.solutions.holistic.Holistic(static_image_mode=False,
                                                       model_complexity=model_complexity,
                                                       refine_face_landmarks=False)

    def process(self, frame_bgr: np.ndarray):
        """One BGR frame -> kp (54,3) float32 with NaN for missing, mask (54,) uint8.
        Same layout and conventions as extract_keypoints.extract_video."""
        import cv2
        result = self.holistic.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        kp = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
        mask = np.zeros(N_POINTS, dtype=np.uint8)
        if result.left_hand_landmarks:
            kp[LEFT], _ = landmarks_to_array(result.left_hand_landmarks)
            mask[LEFT] = 1
        if result.right_hand_landmarks:
            kp[RIGHT], _ = landmarks_to_array(result.right_hand_landmarks)
            mask[RIGHT] = 1
        if result.pose_landmarks:
            kp[POSE], _ = landmarks_to_array(result.pose_landmarks, POSE_IDS)
            mask[POSE] = 1
        return kp, mask

    def close(self):
        self.holistic.close()


def resample_to_fps(times: np.ndarray, kp: np.ndarray, mask: np.ndarray, fps: float = TRAIN_FPS):
    """Frames captured at uneven times (seconds) -> a regular `fps` sequence.

    For each new time step: linear interpolation between the two neighbouring frames when
    both have the point, otherwise the nearest frame (and its mask). Missing stays NaN/0.
    """
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 2:
        return kp.copy(), mask.copy()
    t_new = np.arange(times[0], times[-1] + 1e-9, 1.0 / fps)
    i1 = np.clip(np.searchsorted(times, t_new, side="right"), 1, len(times) - 1)
    i0 = i1 - 1
    span = np.maximum(times[i1] - times[i0], 1e-9)
    w = np.clip((t_new - times[i0]) / span, 0, 1)
    near = np.where(w < 0.5, i0, i1)
    both = (mask[i0] == 1) & (mask[i1] == 1)
    interp = (1 - w)[:, None, None] * kp[i0] + w[:, None, None] * kp[i1]
    out = np.where(both[..., None], interp, kp[near]).astype(np.float32)
    new_mask = mask[near].copy()
    out[new_mask == 0] = np.nan                         # missing points stay NaN
    return out, new_mask


def letter_confidences(probs: np.ndarray) -> list[tuple[str, float]]:
    """Greedy CTC path -> [(letter, peak probability within its frames), ...]."""
    best = probs.argmax(axis=-1)
    out, prev = [], None
    for t, c in enumerate(best):
        if c != BLANK and c != prev:
            out.append([ID_TO_CHAR[c], float(probs[t, c])])
        elif c != BLANK and c == prev:
            out[-1][1] = max(out[-1][1], float(probs[t, c]))
        prev = c
    return [(a, b) for a, b in out]


class Recognizer:
    """Loads a trained checkpoint + its config and turns keypoints into text."""

    def __init__(self, model_path: str, config_path: str, beam_width: int | None = None,
                 threads: int = 2):
        torch.set_num_threads(threads)
        self.cfg = yaml.safe_load(open(config_path))
        self.pcfg = PreprocessConfig.from_dict(self.cfg["preprocess"])
        from src.data.preprocess import feature_dim
        self.model = build_model(self.cfg["model"], feature_dim(self.pcfg), NUM_CLASSES,
                                 self.cfg["preprocess"])
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.ckpt_epoch = ck.get("epoch")
        self.ckpt_val_cer = ck.get("val_cer")
        self.beam_width = beam_width or self.cfg["train"].get("beam_width", 10)

    @torch.no_grad()
    def recognize(self, kp: np.ndarray, mask: np.ndarray, width: float, height: float) -> dict:
        """kp (T,54,3) with NaN for missing points, mask (T,54) uint8, frame size in pixels.

        Returns {"text", "confidence", "greedy", "letters": [(char, prob)], "frames", "ms"}.
        confidence = mean peak probability of the emitted letters (0 if nothing emitted).
        """
        t0 = time.time()
        d = {"kp": kp, "mask": mask, "width": width, "height": height}
        coords, m, _ = clean_and_normalize(d, self.pcfg)
        feats = frame_features(coords, m, self.pcfg)
        x = torch.from_numpy(feats)[None]
        lp = self.model(x, torch.tensor([len(feats)]))[0].numpy()        # (T, C) log-probs
        greedy = decode(greedy_decode(lp))
        text = decode(beam_search_decode(lp, beam_width=self.beam_width))
        letters = letter_confidences(np.exp(lp))
        conf = float(np.mean([p for _, p in letters])) if letters else 0.0
        if text != greedy:                       # per-letter values belong to the greedy path
            letters = [(ch, conf) for ch in text]
        while letters and letters[0][0] == " ":  # same as text.strip()
            letters = letters[1:]
        while letters and letters[-1][0] == " ":
            letters = letters[:-1]
        return {"text": text.strip(), "confidence": round(conf, 3), "greedy": greedy.strip(),
                "letters": [(ch, round(p, 3)) for ch, p in letters], "frames": len(feats),
                "ms": round((time.time() - t0) * 1000, 1)}

    def recognize_video(self, path: str) -> dict:
        """Run MediaPipe on a video file (same function as the training extraction), then
        recognise. Used by the /clips page and the test below."""
        t0 = time.time()
        kp, mask, _, fps, w, h = extract_video(Path(path), MODEL_COMPLEXITY)
        t_mp = time.time() - t0
        res = self.recognize(kp, mask, w, h)
        res["mediapipe_s"] = round(t_mp, 2)
        res["video_fps"] = round(float(fps), 2)
        return res


def main(args):
    import pandas as pd
    rec = Recognizer(args.model, args.config)
    test = json.load(open("data/splits/standard.json"))["test"]
    ann = pd.read_csv(rec.cfg["data"]["annotations"]).set_index("uid")["text"]
    rng = np.random.default_rng(args.seed)
    uids = sorted(rng.choice(test, size=args.n, replace=False).tolist())
    rows = []
    for u in uids:
        r = rec.recognize_video(f"data/raw/isl_fs/videos/{u}.mp4")
        ref = clean_text(ann[u])
        rows.append({"uid": u, "reference": ref, "beam": r["text"], "greedy": r["greedy"],
                     "confidence": r["confidence"], "cer_beam": round(cer([ref], [r["text"]]), 4),
                     "frames": r["frames"], "mediapipe_s": r["mediapipe_s"], "model_ms": r["ms"]})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "test_videos.csv", index=False)
    summary = {"model": args.model, "ckpt_epoch": rec.ckpt_epoch, "n": len(df),
               "cer_beam": cer(df["reference"].tolist(), df["beam"].tolist()),
               "cer_greedy": cer(df["reference"].tolist(), df["greedy"].tolist()),
               "exact_match_beam": int((df["reference"] == df["beam"]).sum()),
               "note": "random test-set videos of the standard split, MediaPipe run live on the mp4"}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/demo_model.pt")
    p.add_argument("--config", default="models/demo_config.yaml")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/demo_infer")
    main(p.parse_args())
