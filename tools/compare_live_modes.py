"""Before/after: live recognition from the low-fps overlay frames vs full-frame-rate.

Plays 3 standard-split TEST clips as a fake webcam in Chromium (same media as the
end-to-end tests), once per mode and run, and records for the first recognised word:
frames used per word, the prediction, CER and the delay after the word ended.

    live_fps   the old path: keypoints of the low-fps JPEG stream (/ws/sign)
    full_rate  the new path: the word cut from the browser's 30 fps recording, MediaPipe
               on every frame (/api/recognize_segment)

--cpu-load N runs N busy processes during the test, to imitate a busy laptop (the
"6 fps processed" situation). The demo server must be running (scripts/run_demo.sh, or
DEMO_PORT=8765 python -m app.server).

    python -m tools.compare_live_modes --port 8000 --runs 2
    python -m tools.compare_live_modes --port 8000 --runs 2 --cpu-load 12 --tag loaded

Output: results/demo_tests/live_modes_<tag>.json and .md
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import pandas as pd

from src.utils.metrics import cer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "demo_tests"
UIDS = ["Azzs12Fapes_seg000", "hVk5kRmbmiE_seg004", "pjZl_1NeN4c_seg007"]


def _busy(stop_at: float):
    while time.time() < stop_at:
        pass


def run_once(p, port: int, media: dict, uid: str, mode: str, timeout: float = 60) -> dict | None:
    b = p.chromium.launch(headless=True, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-video-capture={ROOT / media['videos'][uid]}",
        f"--use-file-for-fake-audio-capture={ROOT / media['silent_wav']}%noloop"])
    ctx = b.new_context(viewport={"width": 1366, "height": 768})
    ctx.add_init_script(f"localStorage.setItem('fullRate', '{1 if mode == 'full_rate' else 0}')")
    page = ctx.new_page()
    page.goto(f"http://localhost:{port}/")
    page.mouse.click(300, 52)
    res, t0 = None, time.time()
    while time.time() - t0 < timeout and not res:
        res = page.evaluate("window.demoState && window.demoState.results[0] || null")
        time.sleep(0.3)
    stats = page.inner_text("#stats")
    b.close()
    if res:
        res["stats"] = stats
    return res


def main(args):
    from playwright.sync_api import sync_playwright
    media = json.load(open(ROOT / "data" / "cache" / "e2e_media" / "media.json"))
    ann = pd.read_csv(ROOT / "data/raw/isl_fs_official/fingerspelling_annotations_updated.csv").set_index("uid")["text"]
    load = []
    if args.cpu_load:
        stop_at = time.time() + 3600
        load = [mp.Process(target=_busy, args=(stop_at,), daemon=True) for _ in range(args.cpu_load)]
        [x.start() for x in load]
        time.sleep(2)
    rows = []
    try:
        with sync_playwright() as p:
            for uid in UIDS:
                ref = ann[uid].lower().strip()
                for mode in ("live_fps", "full_rate"):
                    for run in range(args.runs):
                        r = run_once(p, args.port, media, uid, mode)
                        row = {"uid": uid, "mode": mode, "run": run, "reference": ref,
                               "result_mode": r.get("mode") if r else None,
                               "predicted": r["text"] if r else None,
                               "cer": round(cer([ref], [r["text"]]), 4) if r else None,
                               "frames_live": r.get("frames_live") if r else None,
                               "frames_video": r.get("frames_video") if r else None,
                               "latency_ms": r.get("latency_ms") if r else None,
                               "overlay_stats": r.get("stats") if r else None}
                        rows.append(row)
                        print(row, flush=True)
    finally:
        [x.terminate() for x in load]
    df = pd.DataFrame(rows)
    summary = {}
    for mode, g in df.groupby("mode"):
        ok = g.dropna(subset=["predicted"])
        summary[mode] = {
            "words": len(g), "results": len(ok),
            "exact": int((ok["predicted"] == ok["reference"]).sum()),
            "cer": round(cer(ok["reference"].tolist(), ok["predicted"].tolist()), 4) if len(ok) else None,
            "frames_per_word_mean": round(float((ok["frames_video"] if mode == "full_rate" else ok["frames_live"]).mean()), 1),
            "live_frames_per_word_mean": round(float(ok["frames_live"].mean()), 1),
            "latency_ms_median": int(ok["latency_ms"].median()),
            "fallbacks_to_live_frames": int((ok["result_mode"] == "live_fps_fallback").sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"tag": args.tag, "runs": args.runs, "cpu_load_processes": args.cpu_load,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "clips": UIDS,
            "note": "standard-split test clips played as a fake webcam (signers seen in training)"}
    json.dump({"meta": meta, "summary": summary, "rows": rows},
              open(OUT / f"live_modes_{args.tag}.json", "w"), indent=1)
    lines = [f"# Live recognition: overlay frames vs full frame rate ({args.tag})", "",
             f"{len(UIDS)} test clips x {args.runs} runs, CPU load: {args.cpu_load} busy processes. "
             "Written by `python -m tools.compare_live_modes`.", "",
             "Frames per word: frames the recognised word was made from (full_rate: video frames of the",
             "words that did not fall back). Delay: from the end of the word to the result.", "",
             "| Mode | Results | Exact | CER | Frames per word | Live-stream frames | Median delay (ms) | Fell back (timeout) |",
             "|---|---|---|---|---|---|---|---|"]
    for mode, s in summary.items():
        lines.append(f"| {mode} | {s['results']}/{s['words']} | {s['exact']} | {s['cer']} | "
                     f"{s['frames_per_word_mean']} | {s['live_frames_per_word_mean']} | {s['latency_ms_median']} | "
                     f"{s['fallbacks_to_live_frames']} |")
    lines += ["", "| Clip | Mode | Run | Used | Reference | Predicted | Frames (live / video) | Delay (ms) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['uid']} | {r['mode']} | {r['run']} | {r['result_mode']} | {r['reference']} | {r['predicted']} | "
                     f"{r['frames_live']} / {r['frames_video'] or '–'} | {r['latency_ms']} |")
    (OUT / f"live_modes_{args.tag}.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--cpu-load", type=int, default=0, help="number of busy processes during the test")
    ap.add_argument("--tag", default="idle")
    main(ap.parse_args())
