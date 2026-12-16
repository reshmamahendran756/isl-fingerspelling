"""Two-way ISL conversation demo: FastAPI + WebSockets backend.

Start (from the repo root):   bash scripts/run_demo.sh      (or: python -m app.server)
Open in Chrome:               http://localhost:8000          (backup page: /clips)

Pieces:
  /ws/sign     webcam JPEG frames -> MediaPipe Holistic (worker thread, latest frame only)
               -> SignSession state machine -> Recognizer (our trained model) -> text
  /ws/speech   16 kHz mic audio -> VAD -> Whisper -> partial / final captions
  /api/clips, /api/clip/<uid>.webm, /api/recognize_clip/<uid>   backup page (test videos)
  /api/tts     spoken audio from the backend (pyttsx3) if the browser has no voice
  /api/health  what is loaded (model, VAD, STT)

Everything runs offline on the CPU: models are loaded from models/ only.
"""
import asyncio
import json
import logging
import struct
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.sign_session import RECORDING, SignSession
from app.speech import SR, PhraseSegmenter, Transcriber, make_vad
from src.data.text import clean_text
from src.infer import HolisticTracker, Recognizer, resample_to_fps

ROOT = Path(__file__).resolve().parent.parent          # repo root (relative paths below)
STATIC = ROOT / "app" / "static"
CLIP_CACHE = ROOT / "data" / "cache" / "clips_webm"   # converted test videos (not committed)
TTS_CACHE = ROOT / "data" / "cache" / "tts"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("demo")


def load_demo_config(path: Path = ROOT / "configs" / "demo.yaml") -> dict:
    return yaml.safe_load(open(path))


CFG = load_demo_config()


class Models:
    """Everything heavy, loaded once at start-up."""
    recognizer: Recognizer = None
    transcriber: Transcriber = None
    vad_name: str = "?"
    stt_error: str | None = None
    started = time.time()
    rec_lock = threading.Lock()
    whisper_pool = ThreadPoolExecutor(1, thread_name_prefix="whisper")
    rec_pool = ThreadPoolExecutor(1, thread_name_prefix="recognise")
    clip_pool = ThreadPoolExecutor(1, thread_name_prefix="clips")
    clip_results: dict = {}
    recording: set = set()          # sign connections that are recording right now


def load_models():
    mc = CFG["model"]
    Models.recognizer = Recognizer(str(ROOT / mc["checkpoint"]), str(ROOT / mc["config"]),
                                   beam_width=mc["beam_width"], threads=mc["threads"])
    log.info("sign model loaded: %s (epoch %s)", mc["checkpoint"], Models.recognizer.ckpt_epoch)
    sc = dict(CFG["speech"])
    sc["model_dir"] = str(ROOT / sc["model_dir"])
    Models.vad_name = make_vad(sc).name
    try:
        Models.transcriber = Transcriber(sc)
    except Exception as e:                                # noqa: BLE001 - app still runs (sign side)
        Models.stt_error = str(e)
        log.exception("speech-to-text could not be loaded; captions disabled")


@asynccontextmanager
async def lifespan(_app):
    load_models()                      # before the first request is served
    threading.Thread(target=warm_best_clips, daemon=True).start()   # ★ clips: instant on /clips
    yield


app = FastAPI(title="Two-way ISL Conversation", lifespan=lifespan)


def recognize_safe(kp, mask, w, h) -> dict:
    with Models.rec_lock:
        return Models.recognizer.recognize(kp, mask, w, h)


# ------------------------------------------------------------------ pages + small APIs
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/clips")
def clips_page():
    return FileResponse(STATIC / "clips.html")


@app.get("/api/health")
def health():
    r = Models.recognizer
    return {"ok": r is not None, "model": CFG["model"]["checkpoint"],
            "model_epoch": r.ckpt_epoch if r else None,
            "model_source": (ROOT / "models" / "demo_model_source.txt").read_text().strip()
            if (ROOT / "models" / "demo_model_source.txt").exists() else None,
            "vad": Models.vad_name,
            "stt": Models.transcriber.backend if Models.transcriber else None,
            "stt_error": Models.stt_error, "uptime_s": round(time.time() - Models.started)}


@app.get("/api/config")
def client_config():
    """What the browser needs: feature flags and a few thresholds."""
    return {"features": CFG.get("features", {}), "sign": CFG["sign"],
            "speech": {k: CFG["speech"][k] for k in ("partial_every_s", "end_silence_s")}}


def _test_split():
    split = json.load(open(ROOT / "data" / "splits" / "standard.json"))
    ann_path = ROOT / Models.recognizer.cfg["data"]["annotations"] if Models.recognizer else \
        ROOT / "data/raw/isl_fs_official/fingerspelling_annotations_updated.csv"
    ann = pd.read_csv(ann_path).set_index("uid")["text"]
    return split["test"], ann


@app.get("/api/suggest")
def api_suggest(text: str):
    """B2: closest common name for a recognised text, or {"suggestion": null}."""
    from app.names import load_names, suggest
    if "names" not in Models.__dict__:
        Models.names = load_names(ROOT / "data" / "names.txt")
    return suggest(text, Models.names) or {"suggestion": None}


@app.get("/api/clips")
def list_clips():
    """Test-set clips of the standard split (never training data). Clips listed in
    results/demo_tests/best_clips.json (recognised correctly) come first."""
    test, ann = _test_split()
    best_file = ROOT / "results" / "demo_tests" / "best_clips.json"
    best = json.load(open(best_file)) if best_file.exists() else []
    order = [u for u in best if u in test] + sorted(u for u in test if u not in best)
    return [{"uid": u, "text": clean_text(ann[u]), "best": u in best} for u in order]


def _check_uid(uid: str) -> Path:
    test, _ = _test_split()
    if uid not in test:                              # only test-set videos, no path tricks
        raise HTTPException(404, "not a test-set clip")
    path = ROOT / "data" / "raw" / "isl_fs" / "videos" / f"{uid}.mp4"
    if not path.exists():
        raise HTTPException(404, "video file missing")
    return path


def convert_to_webm(src: Path, dst: Path, max_h: int = 480) -> None:
    """The ISL-FS mp4 files use MPEG-4 Part 2, which Chrome cannot play: re-encode to VP8 WebM."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, max_h / h)
    size = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.webm")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(cv2.resize(frame, size))
    out.release()
    cap.release()
    tmp.rename(dst)


def warm_best_clips():
    """Pre-compute the ★ clips (results/demo_tests/best_clips.json) in the background."""
    f = ROOT / "results" / "demo_tests" / "best_clips.json"
    if not f.exists():
        return
    for uid in json.load(open(f)):
        try:
            src = _check_uid(uid)
            dst = CLIP_CACHE / f"{uid}.webm"
            if not dst.exists():
                convert_to_webm(src, dst)
            if uid not in Models.clip_results:
                res = Models.recognizer.recognize_video(str(src))
                res["total_s"] = res["mediapipe_s"]
                Models.clip_results[uid] = res
        except Exception:                              # noqa: BLE001 - warm-up is optional
            log.exception("warm-up of clip %s failed", uid)
    log.info("best clips pre-computed: %d", len(Models.clip_results))


@app.get("/api/clip/{uid}.webm")
def clip_video(uid: str):
    src = _check_uid(uid)
    dst = CLIP_CACHE / f"{uid}.webm"
    if not dst.exists():
        convert_to_webm(src, dst)
    return FileResponse(dst, media_type="video/webm")


@app.post("/api/recognize_clip/{uid}")
async def recognize_clip(uid: str):
    """Run the SAME pipeline as live signing (MediaPipe -> preprocessing -> model) on a
    test video. Cached, so a second click is instant."""
    src = _check_uid(uid)
    _, ann = _test_split()
    if uid not in Models.clip_results:
        loop = asyncio.get_running_loop()
        t0 = time.time()
        try:
            res = await loop.run_in_executor(Models.clip_pool, Models.recognizer.recognize_video, str(src))
        except Exception as e:                       # noqa: BLE001
            log.exception("clip recognition failed")
            return JSONResponse({"error": f"Could not process this clip: {e}"}, status_code=500)
        res["total_s"] = round(time.time() - t0, 2)
        Models.clip_results[uid] = res
    res = dict(Models.clip_results[uid])
    res["reference"] = clean_text(ann[uid])
    from src.utils.metrics import cer
    res["cer"] = round(cer([res["reference"]], [res["text"]]), 4)
    return res


_tts_lock = threading.Lock()


@app.post("/api/tts")
async def tts(payload: dict):
    """Fallback speech: pyttsx3 (offline) renders a WAV file."""
    text = str(payload.get("text", ""))[:300]
    if not text.strip():
        raise HTTPException(400, "empty text")

    def render() -> bytes:
        import hashlib
        TTS_CACHE.mkdir(parents=True, exist_ok=True)
        out = TTS_CACHE / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")
        if not out.exists():
            with _tts_lock:
                import pyttsx3
                eng = pyttsx3.init()
                eng.setProperty("rate", int(payload.get("rate", 150)))
                eng.save_to_file(text, str(out))
                eng.runAndWait()
                eng.stop()
        return out.read_bytes()

    try:
        data = await asyncio.get_running_loop().run_in_executor(None, render)
    except Exception as e:                           # noqa: BLE001
        log.exception("tts failed")
        raise HTTPException(500, f"tts failed: {e}")
    return Response(data, media_type="audio/wav")


# ------------------------------------------------------------------ sign WebSocket
# thresholds the settings panel may change (per connection), with their allowed range
SIGN_LIMITS = {"start_frames": (2, 15), "stop_lost_s": (0.3, 2.0), "still_s": (0.5, 3.0),
               "max_s": (3.0, 15.0), "min_s": (0.2, 2.0)}

def _overlay(kp: np.ndarray, mask: np.ndarray) -> dict:
    """Keypoints for the canvas overlay (x, y as image fractions, 3 decimals)."""
    def pts(sl):
        return None if not mask[sl.start] else np.round(kp[sl, :2], 3).tolist()
    return {"l": pts(slice(0, 21)), "r": pts(slice(21, 42)), "pose": pts(slice(42, 54))}


@app.websocket("/ws/sign")
async def ws_sign(ws: WebSocket):
    """Binary messages from the browser: 8-byte little-endian float64 timestamp (ms) + JPEG.
    Only the LATEST frame is processed; older ones are dropped when MediaPipe is busy."""
    await ws.accept()
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(1, thread_name_prefix="mediapipe")
    tracker = await loop.run_in_executor(pool, HolisticTracker)    # created in its own thread
    session = SignSession(dict(CFG["sign"]))          # own copy: the settings panel may change it
    slot = {"data": None, "dropped": 0, "received": 0, "closed": False}
    new_frame = asyncio.Event()
    send_lock = asyncio.Lock()
    stats = {"t_last": None, "fps": 0.0, "size": (640, 480), "detect": []}

    async def send(msg: dict):
        async with send_lock:
            await ws.send_text(json.dumps(msg))

    def process(data: bytes):
        t_ms = struct.unpack("<d", data[:8])[0]
        img = cv2.imdecode(np.frombuffer(data[8:], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("bad JPEG frame")
        t0 = time.time()
        kp, mask = tracker.process(img)
        return t_ms / 1000.0, kp, mask, img.shape[1], img.shape[0], (time.time() - t0) * 1000

    async def run_recognition(rec: dict, t_end_wall: float):
        try:
            kp30, m30 = resample_to_fps(rec["times"], rec["kp"], rec["mask"], CFG["sign"]["fps"])
            w, h = stats["size"]
            # share of frames with at least one hand: with (almost) no hands the model
            # still outputs something (e.g. "a"), which must not be shown as a word
            hand_frac = float(np.mean((rec["mask"][:, 0] == 1) | (rec["mask"][:, 21] == 1)))
            res = await loop.run_in_executor(Models.rec_pool, recognize_safe, kp30, m30, w, h)
            no_hands = hand_frac < CFG["sign"]["min_hand_frac"]
            empty = no_hands or not res["text"] or res["confidence"] < CFG["sign"]["min_conf"]
            msg = ("No hands seen – please sign again slowly" if no_hands
                   else "Please sign again slowly" if empty else "")
            await send({"type": "result", **res, "empty": empty, "hand_frac": round(hand_frac, 2),
                        "message": msg,
                        "duration": round(rec["duration"], 2), "reason": rec["reason"],
                        "latency_ms": round((time.time() - t_end_wall) * 1000)})
            log.info("sign result: %r conf %.3f (%s, %.1fs)", res["text"], res["confidence"],
                     rec["reason"], rec["duration"])
        except Exception as e:                        # noqa: BLE001
            log.exception("recognition failed")
            await send({"type": "error", "message": f"Recognition failed: {e}"})

    async def receiver():
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    if slot["data"] is not None:
                        slot["dropped"] += 1          # previous frame never processed: drop it
                    slot["data"] = msg["bytes"]
                    slot["received"] += 1
                    new_frame.set()
                elif msg.get("text"):
                    cmd = json.loads(msg["text"])
                    if cmd.get("type") == "reset":
                        session.reset()
                    elif cmd.get("type") == "config":          # B6 settings panel
                        for k, v in cmd.get("sign", {}).items():
                            if k in SIGN_LIMITS:
                                lo, hi = SIGN_LIMITS[k]
                                session.cfg[k] = type(CFG["sign"][k])(min(max(float(v), lo), hi))
                        if session.state != RECORDING:
                            session.reset()                    # new start_frames -> new buffer
                    elif cmd.get("type") == "rec_start":       # backup Record button
                        session.manual_start()
                    elif cmd.get("type") == "rec_stop":
                        slot["manual_stop"] = True             # handled by the worker
        finally:
            slot["closed"] = True
            new_frame.set()

    async def worker():
        while True:
            await new_frame.wait()
            new_frame.clear()
            if slot["closed"]:
                return
            data, slot["data"] = slot["data"], None
            if data is None:
                continue
            try:
                t, kp, mask, w, h, proc_ms = await loop.run_in_executor(pool, process, data)
            except Exception as e:                    # noqa: BLE001 - one bad frame: keep going
                await send({"type": "error", "message": str(e)})
                continue
            stats["size"] = (w, h)
            if stats["t_last"] is not None and t > stats["t_last"]:
                stats["fps"] = 0.8 * stats["fps"] + 0.2 / (t - stats["t_last"])
            stats["t_last"] = t
            hands = int(mask[0]) + int(mask[21])
            stats["detect"] = (stats["detect"] + [hands > 0])[-30:]
            was = session.state
            rec = session.update(t, kp, mask)
            if rec is None and slot.pop("manual_stop", False):
                rec = session.manual_stop()
            # while someone signs, Whisper partials pause (they would slow MediaPipe down)
            if session.state == RECORDING:
                Models.recording.add(id(session))
            else:
                Models.recording.discard(id(session))
            await send({"type": "frame", "state": session.state, **_overlay(kp, mask),
                        "proc_ms": round(proc_ms), "fps": round(stats["fps"], 1),
                        "dropped": slot["dropped"], "hands": hands,
                        "quality": round(float(np.mean(stats["detect"])), 2),
                        "rec_s": round(t - session.start_t, 1) if session.state == RECORDING else 0})
            if was != session.state and session.state == RECORDING:
                log.info("recording started")
            if rec is not None:
                if rec.get("ignored"):
                    await send({"type": "ignored", "duration": round(rec["duration"], 2)})
                else:
                    await send({"type": "status", "state": "recognising"})
                    asyncio.create_task(run_recognition(rec, time.time()))

    try:
        await asyncio.gather(receiver(), worker())
    except WebSocketDisconnect:
        pass
    except Exception:                                 # noqa: BLE001
        log.exception("sign socket error")
    finally:
        Models.recording.discard(id(session))
        pool.submit(tracker.close)
        pool.shutdown(wait=False)
        log.info("sign socket closed (received %d, dropped %d)", slot["received"], slot["dropped"])


# ------------------------------------------------------------------ speech WebSocket
@app.websocket("/ws/speech")
async def ws_speech(ws: WebSocket):
    """Binary messages: 16 kHz mono int16 PCM. Text: {"type": "mute", "value": bool}
    (sent while the browser speaks the signer's words, so we do not caption ourselves)."""
    await ws.accept()
    if Models.transcriber is None:
        await ws.send_text(json.dumps({"type": "error", "message": "Speech recognition is not available: "
                                       + str(Models.stt_error)}))
    sc = CFG["speech"]
    seg = PhraseSegmenter(sc, make_vad(sc))
    loop = asyncio.get_running_loop()
    state = {"muted": False, "partial_busy": False, "lang": None, "phrase_id": 0}
    send_lock = asyncio.Lock()

    async def send(msg):
        async with send_lock:
            await ws.send_text(json.dumps(msg))

    async def do_partial(audio, pid):
        try:
            text, lang = await loop.run_in_executor(Models.whisper_pool, Models.transcriber.transcribe,
                                                    audio, state["lang"])
            state["lang"] = lang
            if pid == state["phrase_id"] and text:
                await send({"type": "partial", "text": text, "id": pid})
        except Exception:                              # noqa: BLE001
            log.exception("partial transcription failed")
        finally:
            state["partial_busy"] = False

    async def do_final(audio, pid, t_end, lang_hint):
        try:
            # reuse the language found by a partial of this phrase (saves one Whisper pass)
            text, lang = await loop.run_in_executor(Models.whisper_pool, Models.transcriber.transcribe,
                                                    audio, lang_hint)
            await send({"type": "final", "text": text, "language": lang, "id": pid,
                        "audio_s": round(len(audio) / SR, 2),
                        "latency_ms": round((time.time() - t_end) * 1000)})
            log.info("speech final (%s): %r", lang, text)
        except Exception as e:                         # noqa: BLE001
            log.exception("final transcription failed")
            await send({"type": "error", "message": f"Speech recognition failed: {e}"})

    async def handle(events):
        for kind, audio in events:
            if kind == "start":
                state["phrase_id"] += 1
                state["lang"] = None
                await send({"type": "speech_start", "id": state["phrase_id"]})
            elif kind == "partial" and not state["partial_busy"] and not Models.recording:
                state["partial_busy"] = True
                asyncio.create_task(do_partial(audio, state["phrase_id"]))
            elif kind == "final":
                asyncio.create_task(do_final(audio, state["phrase_id"], time.time(), state["lang"]))
            elif kind == "drop":
                await send({"type": "speech_drop", "id": state["phrase_id"]})

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text"):
                cmd = json.loads(msg["text"])
                if cmd.get("type") == "mute":
                    state["muted"] = bool(cmd.get("value"))
                    seg.reset()                       # forget half-heard audio
                elif cmd.get("type") == "ptt" and Models.transcriber is not None:
                    await handle(seg.ptt(bool(cmd.get("value"))))
                continue
            if not msg.get("bytes") or state["muted"] or Models.transcriber is None:
                continue
            chunk = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
            await handle(seg.push(chunk))
    except WebSocketDisconnect:
        pass
    except Exception:                                  # noqa: BLE001
        log.exception("speech socket error")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:                                  # noqa: BLE001
        return "?"


if __name__ == "__main__":
    import uvicorn
    log.info("starting demo server, git %s", git_commit())
    import os
    port = int(os.environ.get("DEMO_PORT", CFG["server"]["port"]))   # tests use another port
    uvicorn.run(app, host=CFG["server"]["host"], port=port, log_level="info")
