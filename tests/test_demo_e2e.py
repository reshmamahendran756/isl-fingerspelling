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


def launch(p, video: str, audio: str):
    return p.chromium.launch(headless=True, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-video-capture={ROOT / video}",
        f"--use-file-for-fake-audio-capture={ROOT / audio}%noloop"])
    # no "--autoplay-policy" override: like real Chrome, audio needs one click (see open_page)


def open_page(browser, path: str = "/"):
    """New page at 1366x768; clicks once on the page like a real user (Chrome only allows
    sound and may keep the microphone's audio suspended until the first click)."""
    page = browser.new_page(viewport={"width": 1366, "height": 768}, accept_downloads=True)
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


@pytest.mark.parametrize("uid", SIGN_UIDS)
def test_live_sign_recognition(server, media, uid):
    """Test video as webcam -> page auto-starts -> recording starts by itself -> result in chat."""
    from playwright.sync_api import sync_playwright

    from src.utils.metrics import cer
    import pandas as pd
    ref = _clean(pd.read_csv(ROOT / "data/raw/isl_fs_official/fingerspelling_annotations_updated.csv")
                 .set_index("uid")["text"][uid])
    with sync_playwright() as p:
        b = launch(p, media["videos"][uid], media["silent_wav"])
        page, errors = open_page(b)
        res = wait_for(page, "window.demoState && window.demoState.results.length && window.demoState.results[0]", 45)
        time.sleep(1.0)                                 # let the chat animation finish
        page.screenshot(path=str(OUT / f"live_sign_{uid}.png"))
        saw_rec = page.evaluate("window.demoState.sawRecording === true")
        chat = page.inner_text("#chat")
        b.close()
    assert not errors, f"JavaScript errors: {errors}"
    assert saw_rec, "recording never started by itself"
    assert res, "no recognition result within 45 s"
    text = res["text"]
    RESULTS[f"live_sign_{uid}"] = {"reference": ref, "predicted": text, "confidence": res["confidence"],
                                   "cer": round(cer([ref], [text]), 4), "latency_ms": res["latency_ms"],
                                   "duration_s": res["duration"], "stop_reason": res["reason"]}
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
    """The app must work offline: no http(s) URLs to other hosts in the app code."""
    bad = []
    for f in list((ROOT / "app").rglob("*.py")) + list((ROOT / "app" / "static").rglob("*")):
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
