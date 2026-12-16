"""How much does the live frame rate hurt recognition? (demo diagnostics, no browser)

The live app only processes the newest webcam frame, so on a busy CPU MediaPipe sees maybe
10-20 of the 30 frames per second. This script imitates that on test-set clips of the
standard split: keep only the frames a processor running at `rate` fps would see, run
MediaPipe Holistic (tracking mode, same settings) on those frames only, resample to 30 fps
with the real timestamps (src.infer.resample_to_fps), and recognise. Then CER per rate.

    nice -n 10 python -m tools.live_sim --n 20 --rates 30 20 10
    -> results/demo_live_sim/summary.json + per_clip.csv
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.text import clean_text
from src.infer import HolisticTracker, Recognizer, resample_to_fps
from src.utils.metrics import cer


def frames_and_times(path: str):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, np.arange(len(frames)) / fps


def run_rate(frames, times, rate: float):
    """MediaPipe on the frames a `rate`-fps processor would pick (newest frame each time)."""
    tracker = HolisticTracker()
    kps, masks, ts = [], [], []
    free = 0.0                                # when the processor is free again
    for i, (f, t) in enumerate(zip(frames, times)):
        if t >= free:
            start = t                         # idle: process this frame as soon as it arrives
        elif i + 1 == len(times) or times[i + 1] > free:
            start = free                      # busy until `free`; then this is the newest frame
        else:
            continue                          # a newer frame arrives before we are free: dropped
        kp, m = tracker.process(f)
        kps.append(kp); masks.append(m); ts.append(t)
        free = start + 1.0 / rate
    tracker.close()
    return np.array(ts), np.stack(kps), np.stack(masks)


def main(args):
    rec = Recognizer(args.model, args.config)
    test = json.load(open("data/splits/standard.json"))["test"]
    ann = pd.read_csv(rec.cfg["data"]["annotations"]).set_index("uid")["text"]
    rng = np.random.default_rng(args.seed)
    uids = sorted(rng.choice(test, size=args.n, replace=False).tolist())
    rows = []
    for u in uids:
        frames, times = frames_and_times(f"data/raw/isl_fs/videos/{u}.mp4")
        h, w = frames[0].shape[:2]
        ref = clean_text(ann[u])
        for rate in args.rates:
            ts, kp, m = run_rate(frames, times, rate)
            kp30, m30 = resample_to_fps(ts, kp, m, 30.0)
            r = rec.recognize(kp30, m30, w, h)
            rows.append({"uid": u, "rate": rate, "reference": ref, "predicted": r["text"],
                         "cer": cer([ref], [r["text"]]), "frames_processed": len(ts)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_clip.csv", index=False)
    summary = {"model": args.model, "n_clips": len(uids), "seed": args.seed,
               "cer_beam_by_rate": {str(r): cer(g["reference"].tolist(), g["predicted"].tolist())
                                    for r, g in df.groupby("rate")},
               "exact_by_rate": {str(r): int((g["reference"] == g["predicted"]).sum())
                                 for r, g in df.groupby("rate")}}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/demo_model.pt")
    p.add_argument("--config", default="models/demo_config.yaml")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rates", type=float, nargs="+", default=[30, 20, 10])
    p.add_argument("--out", default="results/demo_live_sim/epoch32")
    main(p.parse_args())
