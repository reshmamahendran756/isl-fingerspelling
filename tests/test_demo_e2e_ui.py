"""End-to-end browser tests for the two-person layout (2026-12-17).

Same set-up as tests/test_demo_e2e.py (Chromium + fake camera/mic, a running demo server or
one started for the tests). Run from the repo root:
    python -m pytest tests/test_demo_e2e_ui.py -v
Messages are injected into the page's own handlers (onSignMessage / onSpeechMessage), the same
code path a real server message takes, so the checks do not depend on recognition accuracy.
Results: results/demo_tests/e2e_results.json (key "ui_*"), screenshots in results/demo_tests/.
"""
import time

import pytest

from tests.test_demo_e2e import (OUT, RESULTS, URL, launch, media, open_page, server,  # noqa: F401 (fixtures)
                                 wait_for)

pytestmark = [pytest.mark.browser, pytest.mark.data]
pytest.importorskip("playwright")

SIGNED = "priya"
SPOKEN = "Hello Priya, please take a seat."


def _side(page, selector: str) -> str:
    """'left' or 'right': where a chat bubble really sits on screen, measured against its
    chat column (the computed align-self keyword differs between Chromium versions)."""
    return page.evaluate(f"""(() => {{ const m = document.querySelector('{selector}');
        const b = m.getBoundingClientRect(), c = m.parentElement.getBoundingClientRect();
        const gapLeft = b.left - c.left, gapRight = c.right - b.right;
        return Math.abs(gapLeft - gapRight) < 2 ? 'centre' : (gapLeft < gapRight ? 'left' : 'right'); }})()""")


def test_two_person_layout(server, media):
    """Signer panel (green, left) vs speaker panel (blue, right); chat bubbles on the matching
    side with name + time; the caption bar shows ONLY the speaker; both status lines change."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = launch(p, media["blank_video"], media["silent_wav"])
        page, errors = open_page(b)
        assert wait_for(page, "window.demoState.camOn && window.demoState.micOn", 20), "camera/mic did not start"
        assert "Signer (ISL)" in page.inner_text("#signer-panel h2")
        assert "Speaker (voice)" in page.inner_text("#speaker-panel h2")
        status = {"signer_idle": page.inner_text("#signer-status"),
                  "speaker_idle": wait_for(page, "document.getElementById('speaker-status').innerText.trim() === 'Listening' && 'Listening'", 10)}
        assert status["signer_idle"].strip() == "Waiting"
        assert status["speaker_idle"] == "Listening"

        # signer: recording -> recognising -> result
        page.evaluate("onSignMessage({type: 'status', state: 'recognising'})")
        status["signer_recognising"] = page.inner_text("#signer-status").strip()
        page.evaluate(f"""onSignMessage({{type: 'result', text: '{SIGNED}', confidence: 0.93, mode: 'live_fps',
                        letters: [['p',.95],['r',.9],['i',.9],['y',.8],['a',.95]], duration: 1.4, latency_ms: 900,
                        frames_live: 30, empty: false, message: ''}})""")
        status["signer_after_result"] = page.inner_text("#signer-status").strip()
        # speaker: partial (grey, Transcribing) -> final (Listening)
        page.evaluate("onSpeechMessage({type: 'speech_start', id: 901})")
        page.evaluate("onSpeechMessage({type: 'partial', id: 901, text: 'Hello Priya'})")
        status["speaker_partial"] = page.inner_text("#speaker-status").strip()
        partial_grey = page.evaluate("!!document.querySelector('#speaker-live .partial')")
        page.evaluate(f"onSpeechMessage({{type: 'final', id: 901, text: '{SPOKEN}', latency_ms: 800, audio_s: 2.0}})")
        status["speaker_final"] = page.inner_text("#speaker-status").strip()

        sides = {"signer": _side(page, ".msg.signer"), "speaker": _side(page, ".msg.speaker")}
        colours = page.evaluate("""[getComputedStyle(document.querySelector('.msg.signer')).borderTopColor,
                                    getComputedStyle(document.querySelector('.msg.speaker')).borderTopColor]""")
        who = [page.inner_text(".msg.signer .who"), page.inner_text(".msg.speaker .who")]
        caption, label = page.inner_text("#caption"), page.inner_text(".caption-label")
        live = page.inner_text("#speaker-live")
        words = page.inner_text("#signer-words")
        n_spoken = page.evaluate(f"window.demoState.spoken.filter(t => t === '{SIGNED}').length")
        page.click("#btn-speak-again")
        n_spoken_after = page.evaluate(f"window.demoState.spoken.filter(t => t === '{SIGNED}').length")
        page.screenshot(path=str(OUT / "ui_two_person_layout.png"))
        b.close()
    RESULTS["ui_two_person_layout"] = {"status": status, "sides": sides, "bubble_colours": colours, "who": who,
                                       "caption": caption, "caption_label": label}
    assert not errors, errors
    assert status["signer_recognising"] == "Recognising"
    assert status["signer_after_result"] == "Waiting"
    assert status["speaker_partial"] == "Transcribing" and partial_grey
    assert status["speaker_final"] == "Listening"
    assert sides == {"signer": "left", "speaker": "right"}
    assert colours[0] == "rgb(47, 191, 136)" and colours[1] == "rgb(61, 139, 255)"     # green / blue
    assert "Signer" in who[0] and "Speaker" in who[1]
    assert all(":" in w for w in who), "no time in the name label"
    assert label.strip().startswith("🎤 Speaker says:") or "Speaker says:" in label
    # exactly the speaker's sentence and nothing else (the sentence itself contains the signed
    # name "Priya", so "SIGNED not in caption" cannot be used)
    assert caption.strip() == SPOKEN, f"caption bar must show only the speaker: {caption!r}"
    assert SPOKEN in live
    assert SIGNED in words
    assert n_spoken_after == n_spoken + 1, "Speak again did not speak the last word"


def test_recording_status_from_camera(server, media):
    """Real path: a test clip plays as the webcam -> the signer status goes to Recording."""
    from playwright.sync_api import sync_playwright
    uid = "Azzs12Fapes_seg000"
    with sync_playwright() as p:
        b = launch(p, media["videos"][uid], media["silent_wav"])
        page, errors = open_page(b)
        seen = wait_for(page, "window.demoState.signerStatus === 'recording' && "
                              "document.getElementById('signer-status').innerText", 40)
        b.close()
    RESULTS["ui_recording_status"] = {"uid": uid, "shown": seen}
    assert seen and seen.strip().startswith("Recording"), seen
    assert not errors, errors


# ------------------------------------------------------------------ alphabet page
def _canvas_hash(page, selector: str) -> int:
    return page.evaluate(f"""(() => {{ const c = document.querySelector('{selector}');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let h = 0; for (let i = 0; i < d.length; i += 7) h = (h * 31 + d[i]) | 0; return h; }})()""")


def test_alphabet_page(server):
    """Top-bar link -> /alphabet: note, 26 animated skeletons from our data (no <img>),
    click a letter -> bigger view with a speed slider and the letter spoken."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page, errors = open_page(b)
        page.click("#alphabet-link")
        page.wait_for_url("**/alphabet")
        page.wait_for_selector(".letter-card canvas", timeout=60000)
        note = page.inner_text("#alphabet-note")
        letters = page.evaluate("window.alphabetState.letters")
        n_canvas = page.locator(".letter-card canvas").count()
        n_img = page.locator("img").count()
        h1 = _canvas_hash(page, ".letter-card[data-letter=a] canvas")
        moved = False
        for _ in range(20):                                  # the skeleton must move (looping animation)
            page.wait_for_timeout(150)
            if _canvas_hash(page, ".letter-card[data-letter=a] canvas") != h1:
                moved = True
                break
        page.click(".letter-card[data-letter=v]")
        page.wait_for_selector("#letter-modal:not(.hidden)")
        title = page.inner_text("#modal-title")
        page.fill("#speed", "0.8")
        page.dispatch_event("#speed", "input")
        speed = page.inner_text("#speed-value")
        spoken = page.evaluate("window.alphabetState.spoken")
        info = page.inner_text("#modal-info")
        page.screenshot(path=str(OUT / "alphabet_letter.png"))
        page.click("#modal-close")
        page.screenshot(path=str(OUT / "alphabet_grid.png"))
        b.close()
    RESULTS["ui_alphabet"] = {"letters": "".join(letters), "canvases": n_canvas, "animated": moved,
                              "opened": title, "speed": speed, "spoken": spoken, "info": info}
    assert not errors, errors
    assert note.startswith("Examples from the ISL-FS dataset (IIIT Hyderabad, CC BY-NC 4.0).")
    assert "slightly different from a textbook chart" in note
    assert "".join(letters) == "abcdefghijklmnopqrstuvwxyz" and n_canvas == 26
    assert n_img == 0, "the alphabet page must not use images"
    assert moved, "the skeleton is not animated"
    assert title == "Letter V" and speed == "0.80×" and spoken == ["v"]
    assert "ISL-FS clip" in info


# ------------------------------------------------------------------ browser overlay (2026-12-17)
COUNT_WS = """window.__ws = {binary: 0, kp: 0};
const _send = WebSocket.prototype.send;
WebSocket.prototype.send = function (d) {
  if (this.url.includes('/ws/sign')) {
    if (typeof d === 'string') { if (d.includes('"type": "kp"') || d.includes('"type":"kp"')) window.__ws.kp++; }
    else window.__ws.binary++;
  }
  return _send.call(this, d);
};"""


def test_browser_overlay(server, media):
    """A test clip as the webcam: MediaPipe Tasks for JS draws the overlay in the browser
    (fps shown in the corner), only landmarks go to the server (no JPEG frames), the
    automatic start still works, and no host other than localhost is contacted."""
    from playwright.sync_api import sync_playwright
    uid = "Azzs12Fapes_seg000"
    with sync_playwright() as p:
        b = launch(p, media["videos"][uid], media["silent_wav"])
        page, errors = open_page(b, init_js=COUNT_WS)
        outside = []
        page.on("request", lambda r: outside.append(r.url) if not r.url.startswith(("http://localhost",
                "ws://localhost", "data:", "blob:")) else None)
        # the server overlay runs while the models load; then it switches to the browser
        mode = wait_for(page, "window.demoState.overlayMode === 'browser' && 'browser'", 60) or \
            page.evaluate("window.demoState.overlayMode")
        jpeg_at_switch = page.evaluate("window.__ws.binary")
        fps_samples, ms_samples = [], []
        for _ in range(16):                                     # ~8 s of overlay
            time.sleep(0.5)
            fps_samples.append(page.evaluate("window.demoState.overlayFps"))
            ms_samples.append(page.evaluate("window.BrowserPose.info.ms"))
        label = page.inner_text("#overlay-fps")
        drawn = page.evaluate("!!(window.demoState && document.getElementById('overlay').width)")
        rec = wait_for(page, "window.demoState.sawRecording === true", 40)
        ws = page.evaluate("window.__ws")
        info = page.evaluate("[window.demoState.overlayDelegate, window.demoState.overlayNote, "
                             "window.BrowserPose.info.renderer, window.BrowserPose.info.times]")
        page.screenshot(path=str(OUT / "browser_overlay.png"))
        b.close()
    fps = sorted(fps_samples[4:])                               # after the first 2 s
    RESULTS["browser_overlay"] = {"mode": mode, "delegate": info[0], "note": info[1], "renderer": info[2],
                                  "detect_ms_first_30_frames": info[3],
                                  "fps_median": round(fps[len(fps) // 2], 1), "fps_min": round(fps[0], 1),
                                  "detect_ms_median": round(sorted(ms_samples)[len(ms_samples) // 2], 1),
                                  "label": label, "jpeg_frames_while_loading": jpeg_at_switch,
                                  "jpeg_frames_after_switch": ws["binary"] - jpeg_at_switch, "kp_messages": ws["kp"],
                                  "recording_started": bool(rec), "outside_requests": outside}
    assert not errors, errors
    assert mode == "browser", f"overlay mode {mode}: {info}"
    assert ws["binary"] == jpeg_at_switch, f"{ws['binary'] - jpeg_at_switch} JPEG frames sent in browser mode"
    assert ws["kp"] > 20, "no landmark messages sent"
    assert "fps" in label and "browser" in label, label
    # target with a free CPU: 25-30 fps. This is only a sanity floor: the e2e test also runs
    # while other jobs (e.g. keypoint extraction) load the CPU; the real numbers are saved above
    assert fps[len(fps) // 2] >= 10, f"overlay too slow: {fps}"
    assert rec, "the automatic start did not trigger from the browser landmarks"
    assert not outside, f"requests to other hosts: {outside}"
    assert drawn


def test_overlay_fallback_to_server(server, media):
    """If the browser models cannot load, the old server overlay is used (JPEG frames) and a
    small note says so; recognition is not affected."""
    from playwright.sync_api import sync_playwright
    uid = "Azzs12Fapes_seg000"
    with sync_playwright() as p:
        b = launch(p, media["videos"][uid], media["silent_wav"])
        ctx = b.new_context(viewport={"width": 1366, "height": 768})
        ctx.add_init_script(COUNT_WS)
        ctx.route("**/static/vendor/mediapipe/**", lambda route: route.abort())
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL + "/")
        page.mouse.click(300, 52)
        mode = wait_for(page, "window.demoState.overlayMode", 30)
        note = wait_for(page, "window.demoState.overlayNote", 10)
        got_frames = wait_for(page, "window.__ws.binary > 10 && window.__ws.binary", 20)
        label = wait_for(page, "document.getElementById('overlay-fps').innerText.includes('server') && "
                               "document.getElementById('overlay-fps').innerText", 20)
        res = wait_for(page, "window.demoState.results.length && window.demoState.results[0]", 60)
        shown = page.is_visible("#overlay-note")
        page.screenshot(path=str(OUT / "overlay_fallback.png"))
        b.close()
    RESULTS["overlay_fallback"] = {"mode": mode, "note": note, "jpeg_frames": got_frames, "label": label,
                                   "result_mode": res and res.get("mode"), "result": res and res.get("text")}
    assert not errors, errors
    assert mode == "server" and shown and "server overlay" in (note or ""), (mode, note)
    assert got_frames, "the JPEG fallback stream did not start"
    assert label, "fps label does not show the server overlay"
    assert res and res.get("mode") == "full_rate", f"recognition path changed: {res}"
