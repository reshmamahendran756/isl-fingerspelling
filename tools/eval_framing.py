"""Does signer framing (src/framing.py) help? Measured on ISL-FS VALIDATION clips.

A person far from a webcam is simulated by putting each validation video onto a larger
1280x720 "webcam" canvas (grey background), the signer's height = `scale` x 720 px:
    scale 1.0  ~ sitting at a desk in front of a laptop webcam
    scale 0.5  ~ standing a few metres away
Each condition runs Holistic on every frame (fresh tracker per clip, same settings as
training), then the demo model (beam search, no LM), with and without the crop.
Normal clips (no canvas): the crop is used only if it would zoom in >= min_zoom; the tool
counts how many original clips would be cropped at all (0 = they are untouched).

    python -m tools.eval_framing --workers 4                # -> results/framing/val_framing.{json,md}
    python -m tools.eval_framing --measure                  # ISL-FS framing numbers (train set)
"""
import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("results/framing")
VIDEOS = Path("data/raw/isl_fs/videos")
CANVAS = (1280, 720)
_rec = None


def measure() -> dict:
    """Shoulder width / position in ISL-FS train videos (from the stored keypoints)."""
    split = json.load(open("data/splits/standard.json"))
    rows = []
    for u in split["train"]:
        d = np.load(f"data/keypoints/isl_fs/{u}.npz")
        kp, m, W, H = d["kp"], d["mask"], int(d["width"]), int(d["height"])
        ok = (m[:, 42] == 1) & (m[:, 43] == 1)            # pose 11 + 12 = shoulders
        if ok.sum() < 3:
            continue
        ls, rs = kp[ok, 42, :2] * [W, H], kp[ok, 43, :2] * [W, H]
        rows.append((np.median(np.linalg.norm(ls - rs, axis=1)) / W,
                     np.median((ls[:, 0] + rs[:, 0]) / 2) / W, np.median((ls[:, 1] + rs[:, 1]) / 2) / H,
                     H / W))
    a = np.array(rows)
    return {"n_videos": len(a), "shoulder_frac": round(float(np.median(a[:, 0])), 3),
            "mid_x": round(float(np.median(a[:, 1])), 3), "mid_y": round(float(np.median(a[:, 2])), 3),
            "aspect": round(float(np.median(a[:, 3])), 3)}


def iter_frames(path):
    """Frames of a video one by one (memory stays small)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f
    finally:
        cap.release()


def sample(path, scale, n=5) -> list:
    """n frames spread over the clip (after the canvas, if any): for the crop box."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    want = set(np.linspace(0, max(total - 1, 0), n + 2).round().astype(int)[1:-1].tolist())
    out = [f for i, f in enumerate(iter_frames(path)) if i in want]
    return [to_canvas(f, scale) for f in out] if scale is not None else out


def to_canvas(frame, scale: float, canvas=CANVAS, grey: int = 114):
    """The frame shrunk to `scale` x canvas height, centred on a grey canvas."""
    import cv2
    W, H = canvas
    fh = int(round(scale * H))
    fw = int(round(frame.shape[1] * fh / frame.shape[0]))
    small = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA)
    out = np.full((H, W, 3), grey, np.uint8)
    x0, y0 = (W - fw) // 2, (H - fh) // 2
    out[y0:y0 + fh, x0:x0 + fw] = small
    return out


def _init():
    global _rec
    import torch
    torch.set_num_threads(1)
    from src.infer import Recognizer
    _rec = Recognizer("models/demo_model.pt", "models/demo_config.yaml", threads=1)


def run_clip(job):
    """job = (uid, reference, scale or None, crop on/off, min_zoom) -> one result row."""
    from src.framing import crop_frame, signer_box, uncrop_keypoints
    from src.infer import HolisticTracker
    uid, ref, scale, crop, min_zoom = job
    t0 = time.time()
    path = VIDEOS / f"{uid}.mp4"
    box = signer_box(sample(path, scale), min_zoom) if crop else None
    tracker = HolisticTracker()
    kps, masks = [], []
    for f in iter_frames(path):
        if scale is not None:
            f = to_canvas(f, scale)
        H, W = f.shape[:2]
        if box is None:
            kp, m = tracker.process(f)
        else:
            kp, m = tracker.process(crop_frame(f, box))
            kp = uncrop_keypoints(kp, box, W, H)
        kps.append(kp); masks.append(m)
    tracker.close()
    kp, mask = np.stack(kps), np.stack(masks)
    r = _rec.recognize(kp, mask, W, H)
    hands = mask[:, :42].reshape(len(mask), 2, 21)[:, :, 0]
    return {"uid": uid, "reference": ref, "scale": scale, "crop": crop, "box": box,
            "zoom": round(W / (box[2] - box[0]), 2) if box else 1.0,
            "beam": r["text"], "greedy": r["greedy"],
            "any_hand_pct": round(100 * float(hands.any(1).mean()), 1),
            "both_hands_pct": round(100 * float(hands.all(1).mean()), 1),
            "seconds": round(time.time() - t0, 1)}


def count_original_crops(uids, min_zoom) -> dict:
    """How many original (un-padded) validation clips would be cropped at all."""
    from src.framing import signer_box
    n, zooms = 0, []
    for u in uids:
        frames = sample(VIDEOS / f"{u}.mp4", None)
        box = signer_box(frames, min_zoom)
        if box:
            n += 1
            zooms.append(frames[0].shape[1] / (box[2] - box[0]))
    return {"n_clips": len(uids), "cropped": n, "zooms": [round(z, 2) for z in zooms]}


def main(args):
    if args.measure:
        print(json.dumps(measure(), indent=1))
        return
    import pandas as pd
    from src.data.text import clean_text
    from src.utils.metrics import cer
    split = json.load(open("data/splits/standard.json"))
    ann = pd.read_csv("data/raw/isl_fs_official/fingerspelling_annotations_updated.csv").set_index("uid")["text"]
    uids = split["val"][:args.limit] if args.limit else split["val"]
    refs = {u: clean_text(ann[u]) for u in uids}
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    orig = count_original_crops(uids, args.min_zoom)
    print("original clips that would be cropped:", orig, flush=True)
    jobs = [(u, refs[u], s, c, args.min_zoom) for s in args.scales for c in (False, True) for u in uids]
    # "spawn": MediaPipe was already used in this process; forked copies of it crash
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = list(ex.map(run_clip, jobs, chunksize=2))
    df = pd.DataFrame(rows)
    summary = []
    for (s, c), g in df.groupby(["scale", "crop"]):
        summary.append({"scale": s, "crop": c, "n": len(g),
                        "cer_beam": round(cer(g["reference"].tolist(), g["beam"].tolist()), 4),
                        "cer_greedy": round(cer(g["reference"].tolist(), g["greedy"].tolist()), 4),
                        "exact_beam": int((g["reference"] == g["beam"]).sum()),
                        "clips_cropped": int(g["box"].notna().sum()),
                        "median_zoom": float(g["zoom"].median()),
                        "any_hand_pct": round(float(g["any_hand_pct"].mean()), 1),
                        "both_hands_pct": round(float(g["both_hands_pct"].mean()), 1)})
    res = {"split": "val (ISL-FS standard)", "canvas": CANVAS, "min_zoom": args.min_zoom,
           "model": "models/demo_model.pt (beam 10, no LM)", "original_clips": orig,
           "summary": summary, "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(res, open(OUT / "val_framing.json", "w"), indent=1)
    df.to_csv(OUT / "val_framing_clips.csv", index=False)
    lines = ["# Signer framing on ISL-FS validation (tools/eval_framing.py)", "",
             f"Canvas {CANVAS[0]}x{CANVAS[1]} (simulated webcam), signer height = scale x 720 px. "
             f"Crop only if zoom >= {args.min_zoom}. Original clips cropped: {orig['cropped']}/{orig['n_clips']}.",
             "", "| Scale | Crop | CER beam | CER greedy | Exact | Clips cropped | Median zoom | Any hand % | Both hands % |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['scale']} | {'yes' if r['crop'] else 'no'} | {r['cer_beam']} | {r['cer_greedy']} | "
                     f"{r['exact_beam']}/{r['n']} | {r['clips_cropped']} | {r['median_zoom']} | "
                     f"{r['any_hand_pct']} | {r['both_hands_pct']} |")
    (OUT / "val_framing.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--scales", type=float, nargs="*", default=[1.0, 0.5])
    p.add_argument("--min-zoom", type=float, default=1.25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only the first N val clips (smoke test)")
    main(p.parse_args())
