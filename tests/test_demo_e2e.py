"""REAL end-to-end tests of the demo website in Chromium (Playwright), with fake camera/mic.

Chromium is started with
    --use-fake-ui-for-media-stream               (auto-allow camera + mic)
    --use-fake-device-for-media-stream
    --use-file-for-fake-video-capture=<clip.y4m> (a test-set video plays as the webcam)
    --use-file-for-fake-audio-capture=<wav>      (a spoken sentence plays as the mic)
so the page runs exactly as with a person in front of the laptop: no shortcuts in the app.

Run (from the repo root; one command):
    python -m pytest tests/test_demo_e2e.py -v
    DEMO_PORT=8765 python -m pytest tests/test_demo_e2e.py   # use / start a server on another port
    bash scripts/test_offline.sh                              # the same, with NO network at all

If no server answers on the port, the tests start one (python -m app.server) and stop it at the end.
Screenshots + results: results/demo_tests/ (e2e_results.json).
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "demo_tests"
MEDIA = ROOT / "data" / "cache" / "e2e_media"
PORT = int(os.environ.get("DEMO_PORT", "8000"))
URL = f"http://localhost:{PORT}"
RESULTS = {}

# Every test in this file needs a real browser (and most need data/ + models/): CI skips them.
pytestmark = [pytest.mark.browser, pytest.mark.data]

pytest.importorskip("playwright")


def _health() -> dict | None:
    try:
        with urllib.request.urlopen(URL + "/api/health", timeout=2) as r:
            return json.load(r)
    except Exception:                                 # noqa: BLE001
        return None


@pytest.fixture(scope="session")
def server():
    """Use the running demo server, or start one for the tests."""
    proc = None
    if _health() is None:
        env = dict(os.environ, DEMO_PORT=str(PORT), HF_HUB_OFFLINE="1")
        log = open(ROOT / "logs" / f"e2e_server_{PORT}.log", "w")
        proc = subprocess.Popen([sys.executable, "-u", "-m", "app.server"], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        for _ in range(120):
            if _health():
                break
            assert proc.poll() is None, "server exited; see logs/e2e_server_*.log"
            time.sleep(1)
    h = _health()
    assert h and h["ok"], "demo server not healthy"
    yield h
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.load(open(OUT / "e2e_results.json")) if (OUT / "e2e_results.json").exists() else {}
    old.update(RESULTS)
    old["_last_run"] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "server": h}
    json.dump(old, open(OUT / "e2e_results.json", "w"), indent=1)
    if proc:
        proc.terminate()
        proc.wait(10)


@pytest.fixture(scope="session")
def media():
    if not (MEDIA / "media.json").exists():
        subprocess.check_call([sys.executable, "-m", "tools.make_e2e_media"], cwd=ROOT)
    return json.load(open(MEDIA / "media.json"))


def make_upload_media() -> dict:
    """Small files for the upload error tests (written once to data/cache/e2e_media/)."""
    import cv2
    import numpy as np
    out = {"txt": MEDIA / "not_a_video.txt", "blank": MEDIA / "blank_2s.mp4", "long": MEDIA / "long_61s.mp4"}
    out["txt"].write_text("this is not a video\n")
    for key, seconds, fps, size in (("blank", 2, 30, (320, 240)), ("long", 61, 5, (64, 48))):
        if not out[key].exists():
            w = cv2.VideoWriter(str(out[key]), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            for _ in range(int(seconds * fps)):
                w.write(np.zeros((size[1], size[0], 3), np.uint8))
            w.release()
    return out


def launch(p, video: str, audio: str):
    # --use-angle=gl: use the laptop's real GPU (Intel, Mesa) like the user's Chrome does;
    # headless Chromium otherwise draws WebGL in software (SwiftShader), and the browser
    # overlay (MediaPipe JS) would then fall back to the server overlay
    return p.chromium.launch(headless=True, args=[
        "--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu",
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-video-capture={ROOT / video}",
        f"--use-file-for-fake-audio-capture={ROOT / audio}%noloop"])
    # no "--autoplay-policy" override: like real Chrome, audio needs one click (see open_page)


def open_page(browser, path: str = "/", init_js: str | None = None):
    """New page at 1366x768; clicks once on the page like a real user (Chrome only allows
    sound and may keep the microphone's audio suspended until the first click).
    init_js runs before the page's own scripts (e.g. to preset a setting in localStorage)."""
    ctx = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    if init_js:
        ctx.add_init_script(init_js)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL + path)
    page.wait_for_load_state("load")
    page.mouse.click(300, 52)              # the tagline under the title (harmless spot)
    return page, errors


def wait_for(page, js: str, timeout: float):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = page.evaluate(js)
        if v:
            return v
        time.sleep(0.3)
    return None


def _clean(t: str) -> str:
    return re.sub(r"[^a-z ]", "", t.lower()).strip()


SIGN_UIDS = ["Azzs12Fapes_seg000", "hVk5kRmbmiE_seg004", "pjZl_1NeN4c_seg007"]


@pytest.mark.parametrize("mode", ["full_rate", "live_fps"])
@pytest.mark.parametrize("uid", SIGN_UIDS)
def test_live_sign_recognition(server, media, uid, mode):
    """Test video as webcam -> page auto-starts -> recording starts by itself -> result in chat.
    full_rate (default): the word is cut from the browser's 30 fps recording and MediaPipe runs
    on every frame. live_fps: the old path (keypoints of the low-fps overlay stream), switched
    on with the settings toggle, kept as the fallback and for the before/after comparison."""
    from playwright.sync_api import sync_playwright

    from src.utils.metrics import cer
    import pandas as pd
    ref = _clean(pd.read_csv(ROOT / "data/raw/isl_fs_official/fingerspelling_annotations_updated.csv")
                 .set_index("uid")["text"][uid])
    with sync_playwright() as p:
        b = launch(p, media["videos"][uid], media["silent_wav"])
        page, errors = open_page(b, init_js=f"localStorage.setItem('fullRate', '{1 if mode == 'full_rate' else 0}')")
        res = wait_for(page, "window.demoState && window.demoState.results.length && window.demoState.results[0]", 60)
        time.sleep(1.0)                                 # let the chat animation finish
        page.screenshot(path=str(OUT / f"live_sign_{mode}_{uid}.png"))
        saw_rec = page.evaluate("window.demoState.sawRecording === true")
        overlay = page.evaluate("[window.demoState.overlayMode, window.demoState.overlayDelegate]")
        chat = page.inner_text("#chat")
        b.close()
    assert not errors, f"JavaScript errors: {errors}"
    assert saw_rec, "recording never started by itself"
    assert res, "no recognition result within 60 s"
    text = res["text"]
    key = f"live_sign_{uid}" if mode == "full_rate" else f"live_sign_lowfps_{uid}"
    RESULTS[key] = {"mode": res.get("mode"), "reference": ref, "predicted": text,
                    "confidence": res["confidence"], "cer": round(cer([ref], [text]), 4),
                    "latency_ms": res["latency_ms"], "duration_s": res["duration"],
                    "stop_reason": res["reason"], "frames_live": res.get("frames_live"),
                    "frames_video": res.get("frames_video"), "video_fps": res.get("video_fps"),
                    "mediapipe_s": res.get("mediapipe_s"), "server_s": res.get("server_s"),
                    "upload_kb": res.get("upload_kb"), "overlay": overlay}
    assert res.get("mode") == mode, f"expected the {mode} path, got {res.get('mode')}"
    # browser overlay only with full-rate recognition; the low-fps path keeps the server overlay
    assert overlay[0] == ("browser" if mode == "full_rate" else "server"), overlay
    if mode == "full_rate":
        assert res["frames_video"] > res["frames_live"], "full-rate path used no more frames than the live stream"
        assert res["video_fps"] >= 20, f"recording frame rate too low: {res['video_fps']}"
    assert text, "empty result"
    assert text in chat, "result not shown in the chat"


def test_speech_captions(server, media):
    """Spoken English sentence as mic -> grey partial and white final caption + chat message."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["speech_wav"])
        page, errors = open_page(b)
        final = wait_for(page, "window.demoState && window.demoState.finals.find(f => f.text)", 45)
        time.sleep(0.5)
        page.screenshot(path=str(OUT / "speech_captions.png"))
        caption = page.inner_text("#caption")
        chat = page.inner_text("#chat")
        b.close()
    assert final, "no final caption within 45 s"
    words = set(_clean(final["text"]).split())
    expected = {"hello", "token", "number", "please", "wait", "counter"}
    RESULTS["speech_captions"] = {"sentence": media["sentence"], "final": final["text"],
                                  "language": final["language"], "latency_ms": final["latency_ms"],
                                  "expected_words_found": sorted(words & expected)}
    assert len(words & expected) >= 4, f"caption does not match the sentence: {final['text']}"
    assert final["text"] in caption and final["text"] in chat


def test_clips_page(server):
    """Backup page: pick the first clip -> it plays -> recognised -> true vs predicted shown."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page, errors = open_page(b, "/clips")
        page.wait_for_selector(".clip-item", timeout=15000)
        page.click(".clip-item >> nth=0")
        res = wait_for(page, "window.clipResults.length && window.clipResults[0]", 90)
        playable = wait_for(page, "document.getElementById('clip-video').readyState >= 2", 20)
        page.screenshot(path=str(OUT / "clips_page.png"))
        pred = page.inner_text("#r-pred")
        b.close()
    assert res, "clip not recognised within 90 s"
    RESULTS["clips_page"] = {"uid": res["uid"], "reference": res["reference"], "predicted": res["text"],
                             "cer": res["cer"], "video_playable": bool(playable)}
    assert pred not in ("", "–")
    assert playable, "clip video did not load in the browser"


def test_no_external_urls():
    """The app must work offline: no http(s) URLs to other hosts in the app code.
    app/static/vendor/ (MediaPipe Tasks for JS, third-party, Apache-2.0) is skipped: its only
    network call (a usage logger) is blocked by the server's CSP header connect-src 'self'
    (tests/test_demo_unit.py, and test_browser_overlay checks no other host is contacted)."""
    bad = []
    vendor = ROOT / "app" / "static" / "vendor"
    for f in list((ROOT / "app").rglob("*.py")) + list((ROOT / "app" / "static").rglob("*")):
        if vendor in f.parents:
            continue
        if f.is_file() and f.suffix in {".py", ".js", ".html", ".css"}:
            for m in re.finditer(r"https?://([^\s\"'`/:)]+)", f.read_text()):
                if m.group(1) not in ("localhost", "127.0.0.1"):
                    bad.append(f"{f.name}: {m.group(0)}")
    assert not bad, bad


def test_backup_buttons_and_empty_result(server, media):
    """Record button with nobody in view -> empty result -> 'Please sign again slowly'.
    Hold-to-talk on silence -> a final (empty) phrase comes back; nothing crashes."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["silent_wav"])
        page, errors = open_page(b)
        assert wait_for(page, "document.getElementById('conn-sign').classList.contains('on') && "
                              "document.getElementById('conn-speech').classList.contains('on')", 20)
        time.sleep(1.0)
        page.click("#btn-rec")
        time.sleep(1.5)
        page.click("#btn-rec")
        res = wait_for(page, "window.demoState.results.length && window.demoState.results[0]", 20)
        box = page.locator("#btn-ptt").bounding_box()
        page.mouse.move(box["x"] + 5, box["y"] + 5)
        page.mouse.down()
        time.sleep(1.5)
        page.mouse.up()
        fin = wait_for(page, "window.demoState.finals.length && window.demoState.finals[0]", 30)
        page.screenshot(path=str(OUT / "backup_buttons.png"))
        chat = page.inner_text("#chat")
        b.close()
    assert not errors, errors
    assert res, "Record button gave no result"
    RESULTS["backup_buttons"] = {"record_result": res["text"], "empty": res["empty"],
                                 "ptt_final": fin and fin["text"], "ptt_audio_s": fin and fin["audio_s"]}
    assert res["empty"], f"nobody in view, but the result was {res['text']!r}"
    assert "please sign again slowly" in chat.lower()
    assert fin, "push-to-talk gave no final"


def _feature_on(name: str) -> bool:
    import yaml
    return bool(yaml.safe_load(open(ROOT / "configs" / "demo.yaml")).get("features", {}).get(name))


def test_ui_extras(server, media):
    """Part B extras that are switched on in configs/demo.yaml (each part skips if off).
    A fake result is injected into the page's own message handler (same code path as a real one)."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["silent_wav"])
        page, errors = open_page(b)
        wait_for(page, "document.getElementById('conn-sign').classList.contains('on')", 20)
        checked = []
        if _feature_on("name_correction"):
            page.evaluate("""onSignMessage({type: 'result', text: 'mumbal', confidence: 0.8, greedy: 'mumbal',
                             letters: [['m',.9],['u',.9],['m',.9],['b',.9],['a',.8],['l',.5]], duration: 1.2,
                             latency_ms: 100, reason: 'test', empty: false, message: ''})""")
            page.wait_for_selector(".suggest button", timeout=10000)
            assert "mumbai" in page.inner_text(".suggest")
            page.click(".suggest button >> text=Yes")
            assert page.inner_text(".msg.signer .body").strip() == "mumbai"
            checked.append("name_correction")
        if _feature_on("quick_phrases"):
            page.click(".quick-btn >> text=Thank you")
            wait_for(page, "[...document.querySelectorAll('.msg.signer .body')].some(e => e.textContent === 'Thank you')", 5)
            assert "Thank you" in page.inner_text("#chat")
            checked.append("quick_phrases")
        if _feature_on("quality_meter"):
            # the fake camera shows a black frame: the "too dark" warning must appear after ~3 s
            assert page.is_visible("#quality")
            assert wait_for(page, "window.demoState.qualityWarning === true", 10), "no light warning"
            assert "dark" in page.inner_text("#quality-warn").lower()
            checked.append("quality_meter")
        if _feature_on("transcript_download"):
            with page.expect_download() as dl:
                page.click("#btn-download")
            txt = Path(dl.value.path()).read_text()
            (OUT / "transcript_example.txt").write_text(txt)
            assert "Signer: Thank you" in txt or "Signer:" in txt
            checked.append("transcript_download")
        if _feature_on("settings_panel"):
            page.click("#btn-settings")
            page.wait_for_selector("#settings input[type=range]")
            page.screenshot(path=str(OUT / "settings_panel.png"))
            page.select_option("#settings select >> nth=1", "light")
            assert page.evaluate("document.body.classList.contains('light')")
            page.evaluate("""(() => { const r = [...document.querySelectorAll('#settings input[type=range]')]
                               .find(x => x.dataset.key === 'start_frames'); r.value = 7;
                               r.dispatchEvent(new Event('input')); })()""")
            assert page.evaluate("JSON.parse(localStorage.getItem('signCfg')).start_frames") == 7
            page.click("#settings button >> text=Reset to defaults")
            assert not page.evaluate("document.body.classList.contains('light')")
            page.click("#btn-settings")
            checked.append("settings_panel")
        page.screenshot(path=str(OUT / "ui_extras.png"))
        b.close()
    RESULTS["ui_extras"] = {"checked": checked}
    assert not errors, errors


# ------------------------------------------------------------------ uploaded videos
UPLOAD_UIDS = SIGN_UIDS                       # 3 standard-split TEST clips (never trained on)


def _upload(page, path, timeout=120):
    """Choose a file in the hidden input (same as the button) and wait for the outcome."""
    n = page.evaluate("window.demoState.uploads.length")
    page.set_input_files("#upload-input", str(path))
    return wait_for(page, f"window.demoState.uploads.length > {n} && window.demoState.uploads[{n}]", timeout)


def test_upload_videos(server, media):
    """Upload 3 test-set clips (mp4): every frame processed, words recognised, added to the
    chat as 'Signer (video)', video shown with the keypoint overlay, result downloadable.
    Part 3 (2026-12-17): the big button on the main page says "Upload a signing video -> get text
    and speech"; each result goes to the SIGNER panel and is spoken; the signer status goes back
    from "Recognising video" to Waiting / Camera off."""
    from playwright.sync_api import sync_playwright
    import pandas as pd
    from src.utils.metrics import cer
    ann = pd.read_csv(ROOT / "data/raw/isl_fs_official/fingerspelling_annotations_updated.csv").set_index("uid")["text"]
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["silent_wav"])
        page, errors = open_page(b)
        page.wait_for_selector("#btn-upload", state="visible", timeout=10000)
        button = page.inner_text("#btn-upload")
        button_in_signer = page.evaluate("!!document.querySelector('#signer-panel #btn-upload')")
        out = {}
        for uid in UPLOAD_UIDS:
            t0 = time.time()
            n_spoken = page.evaluate("window.demoState.spoken.length")
            r = _upload(page, ROOT / "data/raw/isl_fs/videos" / f"{uid}.mp4")
            assert r and not r.get("error"), f"{uid}: {r}"
            words = [x for x in r["results"] if not x["empty"]]
            assert words, f"{uid}: nothing recognised"
            ref = _clean(ann[uid])
            pred = " ".join(x["text"] for x in words)
            assert wait_for(page, "window.demoState.uploadOverlayDrawn === true", 20), "overlay never drawn"
            playable = wait_for(page, "document.getElementById('upload-video').readyState >= 2", 20)
            panel = page.inner_text("#signer-words")
            spoken_new = page.evaluate(f"window.demoState.spoken.slice({n_spoken})")
            status = page.evaluate("window.demoState.signerStatus")
            out[uid] = {"reference": ref, "predicted": pred, "cer": round(cer([ref], [pred]), 4),
                        "segments": len(r["results"]), "frames_video": [x["frames_video"] for x in r["results"]],
                        "overlay_frames": r["overlayFrames"], "duration_s": r["duration_s"],
                        "seconds_total": round(time.time() - t0, 1), "video_playable": bool(playable),
                        "spoken": spoken_new, "signer_status_after": status}
            assert playable, "uploaded video could not be shown"
            for w in words:                       # every word in the signer panel and in the spoken text
                shown = w["vocab"]["word"] if w.get("vocab") and w["vocab"].get("word") else w["text"]
                assert shown in panel, f"{uid}: '{shown}' not in the signer panel"
                assert any(shown in s for s in spoken_new), f"{uid}: '{shown}' was not spoken"
            assert status in ("waiting", "off"), f"{uid}: signer status stuck at {status}"
        page.screenshot(path=str(OUT / "upload_video.png"))
        with page.expect_download() as dl:
            page.click("#upload-download")
        txt = Path(dl.value.path()).read_text()
        chat = page.inner_text("#chat")
        b.close()
    RESULTS["upload_videos"] = out
    RESULTS["upload_button"] = {"text": button, "in_signer_panel": button_in_signer}
    assert not errors, errors
    assert "Upload a signing video" in button and "get text and speech" in button, button
    assert button_in_signer, "the upload button must be in the signer panel"
    assert chat.count("Signer (video)") >= len(UPLOAD_UIDS)
    last = out[UPLOAD_UIDS[-1]]["predicted"].split()[0]
    assert last in txt, "download does not contain the result"


def test_upload_errors(server, media):
    """Wrong format, a video with no hands, and a video longer than 60 s give clear messages."""
    from playwright.sync_api import sync_playwright
    files = make_upload_media()
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["silent_wav"])
        page, errors = open_page(b)
        page.wait_for_selector("#btn-upload", state="visible", timeout=10000)
        got = {}
        for key, expected in (("txt", "wrong_format"), ("blank", "no_hands"), ("long", "too_long")):
            r = _upload(page, files[key], 60)
            got[key] = {"error": r and r.get("error"), "message": r and r.get("message"),
                        "shown": page.inner_text("#upload-status")}
            assert r and r.get("error") == expected, f"{key}: {r}"
            assert page.is_visible("#upload-status.error")
        b.close()
    RESULTS["upload_errors"] = got
    assert not errors, errors


VOCAB_UID = "2bcHJjXr4oQ_seg000"                 # "rwanda", a standard-split test clip


def test_vocabulary_mode(server, media):
    """Settings: switch on 'Restrict to vocabulary', edit + save the list, upload a clip:
    the chat shows the list word, the raw prediction and the 'Vocabulary mode' label.
    The word list file is restored afterwards."""
    from playwright.sync_api import sync_playwright
    vocab_file = ROOT / "configs" / "demo_vocab.txt"
    original = vocab_file.read_text()
    try:
        with sync_playwright() as p:
            b = launch(p, media["blank_video"], media["silent_wav"])
            page, errors = open_page(b)
            page.click("#btn-settings")
            page.wait_for_selector("#vocab-toggle")
            page.check("#vocab-toggle")
            assert page.is_visible("#vocab-chip"), "no 'Vocabulary mode' label in the top bar"
            page.wait_for_function("document.getElementById('vocab-text').value.includes('rwanda')")
            page.fill("#vocab-text", page.input_value("#vocab-text") + "\nTestword")
            page.click("#vocab-save")
            page.wait_for_function("document.getElementById('vocab-text').value.includes('testword')")
            page.click("#btn-settings")
            r = _upload(page, ROOT / "data/raw/isl_fs/videos" / f"{VOCAB_UID}.mp4")
            chat = page.inner_text("#chat")
            page.screenshot(path=str(OUT / "vocabulary_mode.png"))
            b.close()
        assert "testword" in vocab_file.read_text()
    finally:
        vocab_file.write_text(original)
        urllib.request.urlopen(urllib.request.Request(          # server reloads the original list
            URL + "/api/vocab", data=json.dumps({"text": original}).encode(),
            headers={"Content-Type": "application/json"}, method="POST"), timeout=10)
    words = [x for x in r["results"] if not x["empty"]]
    assert words and words[0].get("vocab"), r
    RESULTS["vocabulary_mode"] = {"raw": words[0]["text"], "vocab_word": words[0]["vocab"]["word"],
                                  "distance": words[0]["vocab"]["distance"]}
    assert words[0]["vocab"]["word"] == "rwanda"
    assert "Vocabulary mode" in chat and "raw prediction" in chat
    assert not errors, errors


def test_model_dropdown_and_camera_report(server, media):
    """Settings -> Sign model lists every model choice (not installed = disabled), switching
    works and the top bar shows the active model; the page asks for 1280x720 and reports
    the camera's real resolution to the server (/api/health -> camera)."""
    from playwright.sync_api import sync_playwright
    models = json.load(urllib.request.urlopen(URL + "/api/models", timeout=5))
    installed = [c for c in models["choices"] if c["installed"]]
    assert installed, "no installed sign model"
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["silent_wav"])
        page, errors = open_page(b)
        page.wait_for_function("document.getElementById('model-info').textContent.length > 3")
        active = next(c for c in models["choices"] if c["key"] == models["active"])
        assert active["label"] in page.inner_text("#model-info")
        page.click("#btn-settings")
        page.wait_for_selector("#model-select option", state="attached")
        opts = page.eval_on_selector_all("#model-select option", "os => os.map(o => [o.value, o.disabled])")
        assert {k for k, _ in opts} == {c["key"] for c in models["choices"]}
        assert all(dis == (not c["installed"]) for (k, dis), c in zip(opts, models["choices"]))
        target = installed[-1]["key"]                    # switch (to itself if only one)
        page.select_option("#model-select", target)
        page.wait_for_function(f"document.getElementById('model-info').textContent.includes({json.dumps(installed[-1]['label'])})")
        page.select_option("#model-select", models["active"])    # back to the default
        page.wait_for_timeout(500)
        cam = page.evaluate("state.camera")
        b.close()
    assert not errors, errors
    h = _health()
    assert h["model_key"] == models["active"]
    assert h["camera"].get("width") == cam["width"] and cam["width"], (h["camera"], cam)
    RESULTS["model_dropdown"] = {"choices": models["choices"], "camera_in_test": cam}


def test_upload_far_signer_uses_framing(server, media):
    """Signer framing (sign.framing): a test clip shrunk onto a 1280x720 canvas (person far
    from the camera, like tools/eval_framing.py at scale 0.35) is uploaded; the server must
    crop to the signer (job.crop set) and still recognise the word. A normal ISL-FS clip
    (large signer) must NOT be cropped."""
    import cv2
    from playwright.sync_api import sync_playwright
    from tools.eval_framing import iter_frames, to_canvas
    cfg = json.load(urllib.request.urlopen(URL + "/api/config", timeout=5))["sign"]
    if not cfg.get("framing"):
        pytest.skip("sign.framing is off")
    uid = SIGN_UIDS[0]
    far = MEDIA / f"far_{uid}.mp4"
    if not far.exists():
        src = ROOT / "data/raw/isl_fs/videos" / f"{uid}.mp4"
        w = cv2.VideoWriter(str(far), cv2.VideoWriter_fourcc(*"mp4v"), 29.97, (1280, 720))
        for f in iter_frames(src):
            w.write(to_canvas(f, 0.35))
        w.release()
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["silent_wav"])
        page, errors = open_page(b)
        page.wait_for_selector("#btn-upload", state="visible", timeout=10000)
        r_far = _upload(page, far)
        r_near = _upload(page, ROOT / "data/raw/isl_fs/videos" / f"{uid}.mp4")
        b.close()
    assert r_far and not r_far.get("error"), r_far
    assert r_far["crop"], "far-away signer was not cropped"
    assert not r_near["crop"], "a large signer must not be cropped"
    pred = " ".join(x["text"] for x in r_far["results"] if not x["empty"])
    RESULTS["upload_far_signer"] = {"uid": uid, "scale": 0.35, "crop": r_far["crop"], "predicted": pred,
                                    "predicted_near": " ".join(x["text"] for x in r_near["results"] if not x["empty"])}
    assert pred, "nothing recognised for the far-away signer"
