"""Soak test: keep one browser connected for a while (fake camera loops a test clip, fake mic
loops a sentence) and check that the server keeps answering and its memory stays flat.

    python -m tools.soak_test --minutes 10      -> results/demo_tests/soak.json
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def server_rss_mb() -> float:
    pid = subprocess.check_output(["pgrep", "-f", "^.venv/bin/python -u -m app[.]server"], text=True).split()[0]
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
    return -1


def main(args):
    media = json.load(open(ROOT / "data/cache/e2e_media/media.json"))
    video = ROOT / list(media["videos"].values())[0]
    samples = []
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-video-capture={video}",
            f"--use-file-for-fake-audio-capture={ROOT / media[args.audio]}"])   # loops
        page = b.new_page(viewport={"width": 1366, "height": 768})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(args.url)
        page.mouse.click(300, 52)
        t0 = time.time()
        while time.time() - t0 < args.minutes * 60:
            time.sleep(30)
            st = page.evaluate("({r: window.demoState.results.length, f: window.demoState.finals.length})")
            samples.append({"t_s": round(time.time() - t0), "rss_mb": round(server_rss_mb(), 1),
                            "sign_results": st["r"], "speech_finals": st["f"]})
            print(samples[-1], flush=True)
        texts = page.evaluate("window.demoState.results.map(r => r.text)")
        b.close()
    out = {"minutes": args.minutes, "samples": samples, "page_errors": errors,
           "sign_texts": texts, "rss_growth_mb": round(samples[-1]["rss_mb"] - samples[0]["rss_mb"], 1)}
    (ROOT / "results/demo_tests").mkdir(parents=True, exist_ok=True)
    out["audio"] = args.audio
    json.dump(out, open(ROOT / args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--audio", default="speech_wav", choices=["speech_wav", "silent_wav"])
    ap.add_argument("--out", default="results/demo_tests/soak.json")
    main(ap.parse_args())
