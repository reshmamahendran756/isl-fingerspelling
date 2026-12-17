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
    extract_timed:   MediaPipe on EVERY frame of a video file (or of a time range of it),
                     with the timestamp of each frame. Used by the demo for full-frame-rate
                     recognition of webcam recordings and for uploaded videos.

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
from src.utils.char_lm import CharNgramLM
from src.utils.metrics import beam_search_nbest, cer, greedy_decode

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


class VideoTooLong(Exception):
    """The video is longer than the allowed maximum (see extract_timed(max_s=...))."""


def extract_timed(path: str, t_range: tuple[float, float] | None = None,
                  max_s: float | None = None, progress=None, on_frame=None, crop=None):
    """MediaPipe Holistic on EVERY frame of a video file, with the same settings as the
    training extraction (src/data/extract_keypoints.extract_video: a fresh tracker in video
    mode, model complexity 1, the same 54 points).

    Unlike extract_video it also returns the timestamp (seconds) of every frame, so it
    works for webcam recordings with an uneven frame rate (browser MediaRecorder webm).

    t_range=(t0, t1): only frames inside this time range go through MediaPipe; the
                      others are decoded and skipped. The tracker starts fresh at t0,
                      like at the start of a training clip.
    max_s:            raise VideoTooLong as soon as a frame later than max_s is read.
    progress(done, total): called every 10 frames (total = 0 if the file does not say).
    on_frame():       called after every frame that went through MediaPipe.
    crop=(x0,y0,x1,y1): MediaPipe sees only this part of every frame (signer framing,
                      src/framing.py); keypoints are mapped back to full-frame coordinates.

    Returns times (T,), kp (T,54,3) NaN = missing, mask (T,54), width, height.
    Raises IOError if the file cannot be read as a video.
    """
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise IOError("cannot open the video file")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30.0            # browser webm files often report nothing
    total = int(max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 0))
    if max_s is not None and total and total / fps > max_s + 0.5:
        cap.release()
        raise VideoTooLong(f"{total / fps:.0f} s")
    tracker = None
    times, kps, masks = [], [], []
    width = height = 0
    i, last_t = 0, -1.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not t > last_t:                          # no usable timestamps: use the frame rate
                t = last_t + 1.0 / fps if i else 0.0
            last_t = t
            i += 1
            if max_s is not None and t > max_s + 0.5:
                raise VideoTooLong(f"more than {max_s:.0f} s")
            if progress and i % 10 == 0:
                progress(i, total)
            if t_range is not None and not (t_range[0] <= t <= t_range[1]):
                if t > t_range[1]:
                    break
                continue
            if tracker is None:
                tracker = HolisticTracker()               # fresh, like extract_video
            height, width = frame.shape[:2]
            if crop is None:
                kp, mask = tracker.process(frame)
            else:
                from src.framing import crop_frame, uncrop_keypoints
                kp, mask = tracker.process(crop_frame(frame, crop))
                kp = uncrop_keypoints(kp, crop, width, height)
            times.append(t); kps.append(kp); masks.append(mask)
            if on_frame:
                on_frame()
    finally:
        cap.release()
        if tracker is not None:
            tracker.close()
    if progress:
        progress(i, total)
    if i == 0:
        raise IOError("no frames could be read (not a supported video?)")
    if not kps:
        return (np.zeros(0), np.zeros((0, N_POINTS, 3), np.float32),
                np.zeros((0, N_POINTS), np.uint8), width, height)
    return np.array(times), np.stack(kps), np.stack(masks), width, height


def video_info(path: str) -> tuple[float, int]:
    """(frames per second, number of frames) as the file states them (0 frames = unknown)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 0))
    cap.release()
    return (fps if 1 <= fps <= 240 else 30.0), n


def extract_parallel(path: str, t_range: tuple[float, float] | None = None, workers: int = 3,
                     max_s: float | None = None, on_frame=None, warmup_s: float = 0.35, crop=None):
    """extract_timed, split over `workers` threads to be faster (MediaPipe releases the GIL,
    so the threads really run at the same time; ~2.5x faster with 3 on our laptop).

    The time range is cut into `workers` equal parts; each thread opens the file itself,
    skips to its part and runs its OWN fresh tracker on every frame of it. A fresh tracker
    needs a few frames to settle, so every part except the first starts `warmup_s` early
    and those warm-up frames are thrown away (with no warm-up, 1 of 4 test clips changed:
    "rwanda" -> "rwamda"). Without a range, the whole file is split (needs a known length;
    otherwise one thread is used). Same return value and errors as extract_timed.
    crop: one crop box for every part (see extract_timed).
    """
    from concurrent.futures import ThreadPoolExecutor
    if t_range is None:
        fps, n = video_info(path)
        if n == 0 or workers <= 1:
            return extract_timed(path, max_s=max_s, on_frame=on_frame, crop=crop)
        if max_s is not None and n / fps > max_s + 0.5:
            raise VideoTooLong(f"{n / fps:.0f} s")
        t_range = (0.0, n / fps + 1.0)
    t0, t1 = t_range
    k = max(1, min(workers, int((t1 - t0) * 10) or 1))     # no parts shorter than 0.1 s
    edges = [t0 + (t1 - t0) * i / k for i in range(k + 1)]
    # half-open parts [a, b): a frame exactly on a boundary belongs to the later part
    parts = [(edges[i], edges[i + 1] - 1e-6 if i < k - 1 else edges[i + 1]) for i in range(k)]

    def run(i_part):
        a, b = parts[i_part]
        start = max(t0, a - warmup_s) if i_part else a
        times, kp, mask, w, h = extract_timed(path, t_range=(start, b), on_frame=on_frame, crop=crop)
        keep = times >= a                         # drop the warm-up frames
        return times[keep], kp[keep], mask[keep], w, h

    with ThreadPoolExecutor(k, thread_name_prefix="mp-part") as ex:
        outs = list(ex.map(run, range(k)))
    outs = [o for o in outs if len(o[0])]
    if not outs:
        return _empty_extraction()
    w, h = outs[0][3], outs[0][4]
    return (np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs]),
            np.concatenate([o[2] for o in outs]), w, h)


def _empty_extraction():
    """extract_timed's return value when no frame was processed."""
    return (np.zeros(0), np.zeros((0, N_POINTS, 3), np.float32), np.zeros((0, N_POINTS), np.uint8), 0, 0)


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


def stretch_probs(probs: np.ndarray, T: int) -> np.ndarray:
    """(T', C) per-frame probabilities -> (T, C), linear interpolation in time."""
    if len(probs) == T:
        return probs
    src = np.linspace(0, len(probs) - 1, T)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, len(probs) - 1)
    w = (src - i0)[:, None]
    return (1 - w) * probs[i0] + w * probs[i1]


@torch.no_grad()
def model_log_probs(model, coords: np.ndarray, mask: np.ndarray, pcfg,
                    speeds=(1.0,), mode: str = "logprob") -> np.ndarray:
    """Cleaned + normalised keypoints -> (T, C) CTC log-probabilities.

    Test-time augmentation (TTA) when `speeds` has several factors, e.g. (0.9, 1.0, 1.1):
    the clip is also played slower / faster (the same time resampling as the training
    augmentation), each version goes through the model, each output is stretched back to
    the original number of frames and they are averaged:
      mode "logprob": the mean of the log-probabilities (then renormalised per frame)
      mode "prob":    the mean of the probabilities
    One model run per speed, so TTA costs ~3x the model time (MediaPipe is unchanged)."""
    from src.data.augment import speed
    T = len(coords)
    acc = None
    for f in speeds:
        if f == 1.0:
            c, m = coords, mask
        else:
            c, m = speed(coords, mask, np.random.default_rng(0), f, f)
        feats = frame_features(c, m, pcfg)
        lp = model(torch.from_numpy(feats)[None], torch.tensor([len(feats)]))[0].numpy()
        if len(speeds) == 1 and f == 1.0:
            return lp                                  # no TTA: exactly the plain output
        lp = lp.astype(np.float64)
        p = stretch_probs(lp if mode == "logprob" else np.exp(lp), T)
        acc = p if acc is None else acc + p
    acc /= len(speeds)
    if mode == "logprob":                          # renormalise: log-softmax per frame
        acc = acc - np.logaddexp.reduce(acc, axis=1, keepdims=True)
        return acc.astype(np.float32)
    return np.log(np.maximum(acc / acc.sum(axis=1, keepdims=True), 1e-30)).astype(np.float32)


class Recognizer:
    """Loads a trained checkpoint + its config and turns keypoints into text.

    Optional (all off by default, switched on from configs/demo.yaml -> recognizer:):
      lm_path, lm_alpha, lm_beta: character LM for spelling correction (src/utils/char_lm.py)
      tta_speeds: test-time augmentation, e.g. [0.9, 1.0, 1.1] (model_log_probs)
    """

    def __init__(self, model_path: str, config_path: str, beam_width: int | None = None,
                 threads: int = 2, lm_path: str | None = None, lm_alpha: float = 0.0,
                 lm_beta: float = 0.0, tta_speeds=None, tta_mode: str = "logprob"):
        torch.set_num_threads(threads)
        self.lm = CharNgramLM.load(lm_path) if lm_path else None
        self.lm_alpha, self.lm_beta = float(lm_alpha), float(lm_beta)
        self.tta_speeds = tuple(tta_speeds) if tta_speeds else (1.0,)
        self.tta_mode = tta_mode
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

        Returns {"text", "confidence", "greedy", "letters": [(char, prob)], "frames", "ms",
                 "candidates": [(text, log-probability), ...]} (the beam search's best
        guesses, most likely first; used by the demo's vocabulary mode).
        confidence = mean peak probability of the emitted letters (0 if nothing emitted).
        """
        t0 = time.time()
        d = {"kp": kp, "mask": mask, "width": width, "height": height}
        coords, m, _ = clean_and_normalize(d, self.pcfg)
        lp = model_log_probs(self.model, coords, m, self.pcfg, self.tta_speeds, self.tta_mode)
        greedy = decode(greedy_decode(lp))
        nbest = beam_search_nbest(lp, beam_width=self.beam_width, n=self.beam_width,
                                  lm=self.lm, alpha=self.lm_alpha, beta=self.lm_beta)
        text = decode(nbest[0][0])
        candidates, seen = [], set()
        for ids, logp in nbest:
            c = decode(ids).strip()
            if c and c not in seen:
                seen.add(c)
                candidates.append((c, round(logp, 3)))
        letters = letter_confidences(np.exp(lp))
        conf = float(np.mean([p for _, p in letters])) if letters else 0.0
        if text != greedy:                       # per-letter values belong to the greedy path
            letters = [(ch, conf) for ch in text]
        while letters and letters[0][0] == " ":  # same as text.strip()
            letters = letters[1:]
        while letters and letters[-1][0] == " ":
            letters = letters[:-1]
        return {"text": text.strip(), "confidence": round(conf, 3), "greedy": greedy.strip(),
                "letters": [(ch, round(p, 3)) for ch, p in letters], "frames": len(lp),
                "candidates": candidates, "ms": round((time.time() - t0) * 1000, 1)}

    def recognize_video(self, path: str) -> dict:
        """Run MediaPipe on a video file (same function as the training extraction), then
        recognise. Used by the /clips page and the test below."""
        t0 = time.time()
        kp, mask, _, fps, w, h, _ = extract_video(Path(path), MODEL_COMPLEXITY)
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
