"""Two-way ISL conversation demo: FastAPI + WebSockets backend.

Start (from the repo root):   bash scripts/run_demo.sh      (or: python -m app.server)
Open in Chrome:               http://localhost:8000          (backup page: /clips)

Pieces:
  /ws/sign     browser overlay (default, 2026-12-17): the browser draws the overlay itself
               (MediaPipe Tasks for JS) and sends only its landmarks ({"type": "kp"}, ~20/s)
               -> SignSession state machine (start/stop). Fallback when the browser models
               cannot load: small webcam JPEG frames (~480x360) -> MediaPipe Holistic (worker
               thread, latest frame only) -> keypoint overlay + the same state machine.
               full_rate (default): the end of a word is sent to the browser as a time range;
               the browser uploads that part of its 30 fps recording to
  /api/recognize_segment   -> MediaPipe on EVERY frame -> Recognizer -> text
               (full_rate off, or as a fallback: the low-fps keypoints are recognised directly)
  /api/upload_video, /api/upload/<job>...   uploaded video -> every frame -> words -> text
  /api/vocab   vocabulary-mode word list (configs/demo_vocab.txt)
  /ws/speech   16 kHz mic audio -> VAD -> Whisper -> partial / final captions
  /api/clips, /api/clip/<uid>.webm, /api/recognize_clip/<uid>   backup page (test videos)
  /alphabet, /api/alphabet   letter reference: one ISL-FS example per letter as a hand skeleton
  /api/tts     spoken audio from the backend (pyttsx3) if the browser has no voice
  /api/health  what is loaded (model, VAD, STT)

Everything runs offline on the CPU: models are loaded from models/ only.
"""
import asyncio
import json
import logging
import mimetypes
import os
import struct
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.sign_session import RECORDING, SignSession, keypoints_from_browser, segment_frames
from app.speech import SR, PhraseSegmenter, Transcriber, make_vad
from app.vocab import load_vocab, match_vocab, parse_vocab, save_vocab
from src.data.text import clean_text
from src.framing import find_signer_box
from src.infer import (HolisticTracker, Recognizer, VideoTooLong, extract_parallel, resample_to_fps,
                       video_info)

ROOT = Path(__file__).resolve().parent.parent          # repo root (relative paths below)
STATIC = ROOT / "app" / "static"
CLIP_CACHE = ROOT / "data" / "cache" / "clips_webm"   # converted test videos (not committed)
TTS_CACHE = ROOT / "data" / "cache" / "tts"
SEGMENT_DIR = ROOT / "data" / "cache" / "segments"   # full-rate webcam clips (deleted after use)
UPLOAD_DIR = ROOT / "data" / "cache" / "uploads"     # uploaded videos (local only, never in git)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("demo")


def load_demo_config(path: Path | None = None) -> dict:
    """configs/demo.yaml, or the file in the DEMO_CONFIG environment variable (experiments)."""
    path = path or Path(os.environ.get("DEMO_CONFIG", ROOT / "configs" / "demo.yaml"))
    return yaml.safe_load(open(path))


CFG = load_demo_config()


class Models:
    """Everything heavy, loaded once at start-up."""
    recognizer: Recognizer = None   # the ACTIVE sign model (Settings -> Model switches it)
    recognizers: dict = {}          # every installed model choice: key -> Recognizer
    active: str | None = None       # key of the active one
    transcriber: Transcriber = None
    vad_name: str = "?"
    stt_error: str | None = None
    started = time.time()
    rec_lock = threading.Lock()
    whisper_pool = ThreadPoolExecutor(1, thread_name_prefix="whisper")
    rec_pool = ThreadPoolExecutor(1, thread_name_prefix="recognise")
    clip_pool = ThreadPoolExecutor(1, thread_name_prefix="clips")
    seg_pool = ThreadPoolExecutor(1, thread_name_prefix="fullrate")    # one word at a time
    upload_pool = ThreadPoolExecutor(1, thread_name_prefix="upload")
    clip_results: dict = {}
    recording: set = set()          # sign connections recording (or recognising) right now
    fullrate_busy = 0               # full-rate words being processed (overlay MediaPipe pauses)
    camera: dict = {}               # last webcam resolution reported by a browser
    jobs: dict = {}                 # uploaded-video jobs: id -> state, progress, results
    vocab: list = []


def model_choices() -> dict:
    """The sign models the demo can switch between (configs/demo.yaml -> model.choices).
    An old config with only model.checkpoint / model.config gives one choice, "base"."""
    mc = CFG["model"]
    if "choices" in mc:
        return mc["choices"]
    return {"base": {"label": "Demo model", "checkpoint": mc["checkpoint"], "config": mc["config"]}}


def load_recognizer(key: str, c: dict) -> Recognizer | None:
    """One model choice -> Recognizer, or None if its checkpoint is not on this laptop.
    A missing LM file only switches the LM off (logged), it never stops the demo."""
    mc = CFG["model"]
    ckpt = ROOT / c["checkpoint"]
    if not ckpt.exists():
        log.warning("model choice %s: %s not found, not offered", key, c["checkpoint"])
        return None
    lm = c.get("lm")
    lm_path = ROOT / lm if lm and (ROOT / lm).exists() else None
    if lm and lm_path is None:
        log.warning("model choice %s: LM %s not found, decoding without LM", key, lm)
    r = Recognizer(str(ckpt), str(ROOT / c["config"]), beam_width=mc["beam_width"],
                   threads=mc["threads"], lm_path=str(lm_path) if lm_path else None,
                   lm_alpha=c.get("lm_alpha", 0.0), lm_beta=c.get("lm_beta", 0.0),
                   tta_speeds=c.get("tta_speeds"), tta_mode=c.get("tta_mode", "logprob"))
    r.key, r.label, r.checkpoint = key, c.get("label", key), c["checkpoint"]
    log.info("sign model %s loaded: %s (epoch %s, LM %s a=%s b=%s, TTA %s)", key, c["checkpoint"],
             r.ckpt_epoch, "on" if r.lm and (r.lm_alpha or r.lm_beta) else "off", r.lm_alpha,
             r.lm_beta, r.tta_speeds)
    return r


def set_active_model(key: str) -> None:
    with Models.rec_lock:                          # never in the middle of a recognition
        Models.recognizer = Models.recognizers[key]
        Models.active = key


def load_models():
    for key, c in model_choices().items():
        r = load_recognizer(key, c)
        if r is not None:
            Models.recognizers[key] = r
    if not Models.recognizers:
        raise RuntimeError("no sign model found (configs/demo.yaml -> model.choices)")
    default = CFG["model"].get("default", next(iter(Models.recognizers)))
    if default not in Models.recognizers:
        log.warning("default model %s not installed; using %s", default, next(iter(Models.recognizers)))
        default = next(iter(Models.recognizers))
    set_active_model(default)
    Models.vocab = load_vocab(ROOT / CFG["vocab"]["file"])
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

# MediaPipe Tasks for JS (app/static/vendor/mediapipe/): an ES module, a wasm binary (must be
# served as application/wasm for fast loading) and .task model files
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".task")

# Offline + privacy: the MediaPipe JS bundle has a built-in usage logger that POSTs to a Google
# server every 60 s. "connect-src 'self'" lets pages talk ONLY to this server (fetch, XHR,
# WebSocket), so the browser blocks that request and the logger stops (nothing leaves the laptop).
CSP = "connect-src 'self'"


@app.middleware("http")
async def content_security_policy(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = CSP
    return response


def recognize_safe(kp, mask, w, h) -> dict:
    with Models.rec_lock:
        return Models.recognizer.recognize(kp, mask, w, h)


def hand_fraction(mask: np.ndarray) -> float:
    """Share of frames with at least one hand."""
    return float(np.mean((mask[:, 0] == 1) | (mask[:, 21] == 1))) if len(mask) else 0.0


def finish_result(res: dict, hand_frac: float, vocab_on: bool) -> dict:
    """Common end of every recognition path (live, full-rate, upload).
    With (almost) no hands the model still outputs something (e.g. "a"), which must not be
    shown as a word. In vocabulary mode the closest list word is added as res["vocab"]
    (the raw prediction stays in res["text"])."""
    no_hands = hand_frac < CFG["sign"]["min_hand_frac"]
    empty = no_hands or not res["text"] or res["confidence"] < CFG["sign"]["min_conf"]
    msg = ("No hands seen – please sign again slowly" if no_hands
           else "Please sign again slowly" if empty else "")
    out = {**res, "empty": empty, "hand_frac": round(hand_frac, 2), "message": msg}
    if vocab_on and not empty:
        out["vocab"] = match_vocab(res.get("candidates", []), Models.vocab)
    return out


def mp_workers() -> int:
    """MediaPipe threads for full-rate / upload processing (config, at most half the CPUs)."""
    return max(1, min(int(CFG["sign"].get("mediapipe_workers", 3)), (os.cpu_count() or 2) // 2))


class FullRateTimeout(Exception):
    """Full-rate processing did not finish within sign.full_rate_timeout_s."""


def framing_box(path, t_range=None):
    """Signer framing (src/framing.py, configs/demo.yaml -> sign.framing): one crop box for
    the whole clip / recorded word, or None (off, no person found, or already large)."""
    sc = CFG["sign"]
    if not sc.get("framing", False):
        return None
    t = time.time()
    try:
        box = find_signer_box(str(path), t_range, n=int(sc.get("framing_frames", 5)),
                              min_zoom=float(sc.get("framing_min_zoom", 1.25)))
    except Exception:                                 # noqa: BLE001 - never block recognition
        log.exception("signer framing failed; using the full frame")
        return None
    log.info("signer framing: %s (%.2f s)", box or "full frame", time.time() - t)
    return box


def recognize_video_part(path: Path, t0: float, t1: float, timeout_s: float | None = None) -> tuple[dict, float]:
    """Full-frame-rate path: MediaPipe on EVERY frame of [t0, t1] (seconds in the file),
    resampled to the training frame rate, then the model. Same pipeline as the training data.
    Returns (recognition result, share of frames with a hand).
    Raises FullRateTimeout after `timeout_s` (default sign.full_rate_timeout_s; the browser
    then falls back)."""
    t_start = time.time()
    deadline = t_start + float(timeout_s or CFG["sign"].get("full_rate_timeout_s", 10))

    def check_deadline():                     # called after every MediaPipe frame
        if time.time() > deadline:
            raise FullRateTimeout()

    box = framing_box(path, (t0, t1))
    times, kp, mask, w, h = extract_parallel(str(path), t_range=(t0, t1), workers=mp_workers(),
                                             on_frame=check_deadline, crop=box)
    t_mp = time.time() - t_start
    if len(times) < 2:
        raise ValueError(f"only {len(times)} frames in the recorded part")
    kp30, m30 = resample_to_fps(times, kp, mask, CFG["sign"]["fps"])
    res = recognize_safe(kp30, m30, w, h)
    span = float(times[-1] - times[0])
    res.update({"frames_video": int(len(times)), "video_fps": round((len(times) - 1) / span, 1) if span else 0,
                "mediapipe_s": round(t_mp, 2), "size": [w, h], "crop": box})
    return res, hand_fraction(mask)


# ------------------------------------------------------------------ pages + small APIs
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/clips")
def clips_page():
    return FileResponse(STATIC / "clips.html")


@app.get("/alphabet")
def alphabet_page():
    return FileResponse(STATIC / "alphabet.html")


_alphabet_lock = threading.Lock()


@app.get("/api/alphabet")
async def api_alphabet():
    """One example of every letter A-Z (hand + arm keypoints, no faces) from the ISL-FS letter
    annotations and our keypoints; built once (~3 s) and cached in data/cache/alphabet/."""
    from app.alphabet import build_alphabet

    def build():
        with _alphabet_lock:                    # two first requests must not build twice
            return build_alphabet()
    try:
        return await asyncio.get_running_loop().run_in_executor(None, build)
    except FileNotFoundError as e:
        raise HTTPException(503, f"alphabet data not available on this laptop: {e.filename}") from e


def model_source(r) -> str | None:
    """The note next to the active checkpoint: models/<name>_source.txt (where it came from)."""
    if r is None:
        return None
    f = ROOT / Path(r.checkpoint).with_name(Path(r.checkpoint).stem + "_source.txt")
    return f.read_text().strip() if f.exists() else None


@app.get("/api/health")
def health():
    r = Models.recognizer
    return {"ok": r is not None, "model": r.checkpoint if r else None,
            "model_key": Models.active, "model_label": r.label if r else None,
            "model_epoch": r.ckpt_epoch if r else None,
            "lm": bool(r and r.lm and (r.lm_alpha or r.lm_beta)),
            "tta": list(r.tta_speeds) if r else None,
            "model_source": model_source(r),
            "vad": Models.vad_name,
            "stt": Models.transcriber.backend if Models.transcriber else None,
            "stt_error": Models.stt_error, "camera": Models.camera, "uptime_s": round(time.time() - Models.started)}


@app.get("/api/models")
def list_models():
    """Model choices for the settings dropdown (installed = its checkpoint exists)."""
    out = []
    for key, c in model_choices().items():
        r = Models.recognizers.get(key)
        out.append({"key": key, "label": c.get("label", key), "installed": r is not None,
                    "epoch": r.ckpt_epoch if r else None,
                    "lm": bool(r and r.lm and (r.lm_alpha or r.lm_beta)),
                    "tta": list(r.tta_speeds) if r else None})
    return {"active": Models.active, "choices": out}


@app.post("/api/model")
async def choose_model(payload: dict):
    """Switch the active sign model (for everyone using this server; reset on restart)."""
    key = str(payload.get("key", ""))
    if key not in Models.recognizers:
        raise HTTPException(404, f"model '{key}' is not installed")
    await asyncio.get_running_loop().run_in_executor(None, set_active_model, key)
    log.info("active sign model -> %s", key)
    return list_models()


@app.get("/api/config")
def client_config():
    """What the browser needs: feature flags and a few thresholds."""
    return {"features": CFG.get("features", {}), "sign": CFG["sign"],
            "speech": {k: CFG["speech"][k] for k in ("partial_every_s", "end_silence_s")},
            "upload": CFG["upload"]}


@app.get("/api/vocab")
def get_vocab():
    return {"words": Models.vocab}


@app.post("/api/vocab")
async def set_vocab(payload: dict):
    """Save the vocabulary-mode word list (settings panel) to configs/demo_vocab.txt."""
    words = parse_vocab(str(payload.get("text", ""))[:20000])
    if not words:
        raise HTTPException(400, "the list is empty (one word per line, letters a-z)")
    save_vocab(ROOT / CFG["vocab"]["file"], words)
    Models.vocab = words
    return {"words": words}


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
    opts = {"full_rate": bool(CFG["sign"].get("full_rate", True)), "vocab": False}
    segments = {}                      # full-rate segments waiting for the browser's upload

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

    async def run_recognition(rec: dict, t_end_wall: float, mode: str = "live_fps", seg_id: str | None = None):
        """Old path (full_rate off, or fallback): recognise the low-fps overlay keypoints.
        Never with BROWSER landmarks (another MediaPipe model than the one the recogniser was
        trained on): then the word is reported as failed and the person signs again."""
        if rec.get("source") == "browser":
            await send({"type": "result", "text": "", "confidence": 0.0, "empty": True, "letters": [],
                        "message": "The 30 fps recording could not be processed. Please sign again.",
                        "mode": "full_rate_failed", "frames_live": len(rec["times"]), "id": seg_id,
                        "duration": round(rec["duration"], 2), "reason": rec["reason"],
                        "latency_ms": round((time.time() - t_end_wall) * 1000)})
            return
        try:
            kp30, m30 = resample_to_fps(rec["times"], rec["kp"], rec["mask"], CFG["sign"]["fps"])
            w, h = stats["size"]
            res = await loop.run_in_executor(Models.rec_pool, recognize_safe, kp30, m30, w, h)
            out = finish_result(res, hand_fraction(rec["mask"]), opts["vocab"])
            await send({"type": "result", **out, "mode": mode, "frames_live": len(rec["times"]), "id": seg_id,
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
                    if cmd.get("type") == "kp":                # browser landmarks (overlay mode)
                        if slot["data"] is not None:
                            slot["dropped"] += 1
                        slot["data"] = cmd
                        slot["received"] += 1
                        new_frame.set()
                    elif cmd.get("type") == "reset":
                        session.reset()
                    elif cmd.get("type") == "config":          # B6 settings panel
                        if "full_rate" in cmd:                 # browser without MediaRecorder: off
                            opts["full_rate"] = bool(cmd["full_rate"])
                        if "vocab" in cmd:
                            opts["vocab"] = bool(cmd["vocab"])
                        for k, v in cmd.get("sign", {}).items():
                            if k in SIGN_LIMITS:
                                lo, hi = SIGN_LIMITS[k]
                                session.cfg[k] = type(CFG["sign"][k])(min(max(float(v), lo), hi))
                        if session.state != RECORDING:
                            session.reset()                    # new start_frames -> new buffer
                    elif cmd.get("type") == "camera":          # what the webcam really gives
                        log.info("webcam: %sx%s at %s fps (asked %sx%s@%s)", cmd.get("width"),
                                 cmd.get("height"), cmd.get("fps"), cmd.get("asked_width"),
                                 cmd.get("asked_height"), cmd.get("asked_fps"))
                        Models.camera = {k: cmd.get(k) for k in ("width", "height", "fps")}
                    elif cmd.get("type") == "rec_start":       # backup Record button
                        session.manual_start()
                    elif cmd.get("type") == "rec_stop":
                        slot["manual_stop"] = True             # handled by the worker
                    elif cmd.get("type") == "fallback":        # full-rate upload failed:
                        rec = segments.pop(cmd.get("id"), None)  # use the low-fps keypoints
                        if rec is not None:
                            asyncio.create_task(run_recognition(rec, time.time(), "live_fps_fallback",
                                                                cmd.get("id")))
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
            browser = isinstance(data, dict)     # landmarks from the browser: no MediaPipe here
            if browser:
                kp, mask = keypoints_from_browser(data.get("l"), data.get("r"), data.get("pose"))
                t = float(data.get("t", 0.0)) / 1000.0
                w, h, proc_ms = int(data.get("w") or 640), int(data.get("h") or 480), 0.0
            else:
                if Models.fullrate_busy:          # a word is being processed at full frame rate:
                    slot["dropped"] += 1          # leave the CPU to it (overlay pauses briefly)
                    continue
                try:
                    t, kp, mask, w, h, proc_ms = await loop.run_in_executor(pool, process, data)
                except Exception as e:                # noqa: BLE001 - one bad frame: keep going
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
            # browser mode: the browser already drew the points, so only the state goes back
            await send({"type": "frame", "state": session.state, **({} if browser else _overlay(kp, mask)),
                        "source": "browser" if browser else "server",
                        "proc_ms": round(proc_ms), "fps": round(stats["fps"], 1),
                        "dropped": slot["dropped"], "hands": hands,
                        "quality": round(float(np.mean(stats["detect"])), 2),
                        "rec_s": round(t - session.start_t, 1) if session.state == RECORDING else 0})
            if was != session.state and session.state == RECORDING:
                log.info("recording started")
            if rec is not None:
                rec["source"] = "browser" if browser else "server"
                if rec.get("ignored"):
                    await send({"type": "ignored", "duration": round(rec["duration"], 2)})
                elif opts["full_rate"]:
                    # the browser cuts [t0 - pad, t1 + pad] from its 30 fps recording and
                    # uploads it to /api/recognize_segment (times = the browser's clock)
                    seg_id = uuid.uuid4().hex[:8]
                    segments[seg_id] = rec
                    while len(segments) > 5:
                        segments.pop(next(iter(segments)))
                    await send({"type": "segment", "id": seg_id, "t0": float(rec["times"][0]),
                                "t1": float(rec["times"][-1]), "pad_before": CFG["sign"]["pad_before_s"],
                                "pad_after": CFG["sign"]["pad_after_s"],
                                "frames_live": len(rec["times"]), "duration": round(rec["duration"], 2),
                                "reason": rec["reason"]})
                    await send({"type": "status", "state": "recognising"})
                else:                             # low-fps path (never with browser landmarks:
                    await send({"type": "status", "state": "recognising"})   # see run_recognition)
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


# ------------------------------------------------------------------ full-rate segments
MAX_SEGMENT_MB = 60


@app.post("/api/recognize_segment")
async def recognize_segment(request: Request, t0: float, t1: float, vocab: int = 0,
                            frames_live: int = 0, duration: float = 0.0, reason: str = "",
                            timeout_s: float = 0.0):
    """Body: the browser's 30 fps webm recording (from the recorder's start). t0, t1:
    the word's time range in that recording (seconds, padding already added).
    timeout_s (optional, 1-60): longer limit sent by the browser overlay mode, which has no
    low-fps keypoints to fall back on (a busy CPU then only makes the result slower).
    MediaPipe runs on EVERY frame of [t0, t1], then the model (see recognize_video_part)."""
    body = await request.body()
    if not body or len(body) > MAX_SEGMENT_MB * 2**20:
        raise HTTPException(413 if body else 400, "recording missing or too large")
    if not (0 <= t0 < t1 <= t0 + 30):
        raise HTTPException(400, "bad time range")
    SEGMENT_DIR.mkdir(parents=True, exist_ok=True)
    path = SEGMENT_DIR / f"{uuid.uuid4().hex}.webm"
    path.write_bytes(body)
    key = "seg-" + path.stem
    limit = min(max(timeout_s, 1.0), 60.0) if timeout_s else float(CFG["sign"].get("full_rate_timeout_s", 10))
    Models.recording.add(key)                 # Whisper partials pause meanwhile (CPU)
    Models.fullrate_busy += 1                 # ... and the overlay MediaPipe too
    t_start = time.time()
    try:
        res, hand_frac = await asyncio.get_running_loop().run_in_executor(
            Models.seg_pool, recognize_video_part, path, t0, t1, limit)
    except FullRateTimeout:
        log.warning("full-rate recognition took more than %s s: browser falls back to live frames", limit)
        return JSONResponse({"error": "timeout"}, status_code=504)
    except Exception as e:                    # noqa: BLE001 - the browser falls back
        log.exception("full-rate recognition failed")
        return JSONResponse({"error": f"full-rate recognition failed: {e}"}, status_code=500)
    finally:
        Models.recording.discard(key)
        Models.fullrate_busy -= 1
        if os.environ.get("DEMO_KEEP_SEGMENTS") == "1":      # debugging: keep the clip + its range
            path.with_suffix(".json").write_text(json.dumps({"t0": t0, "t1": t1, "pad_before": CFG["sign"]["pad_before_s"],
                                                           "pad_after": CFG["sign"]["pad_after_s"]}))
        else:
            path.unlink(missing_ok=True)
    out = finish_result(res, hand_frac, bool(vocab))
    out.update({"type": "result", "mode": "full_rate", "frames_live": frames_live,
                "duration": round(duration, 2), "reason": reason,
                "server_s": round(time.time() - t_start, 2)})
    log.info("full-rate result: %r conf %.3f (%d video frames vs %d live; range %.2f-%.2f s of a "
             "%.0f kB file; MediaPipe %.2f s, total %.2f s)", out["text"], out["confidence"],
             out["frames_video"], frames_live, t0, t1, len(body) / 1024, out["mediapipe_s"], out["server_s"])
    return out


# ------------------------------------------------------------------ uploaded videos
def _overlay_frames(times, kp, mask) -> list:
    """Per-frame overlay points for the uploaded-video player: [t, l, r, pose]."""
    out = []
    for t, k, m in zip(times, kp, mask):
        o = _overlay(k, m)
        out.append([round(float(t), 3), o["l"], o["r"], o["pose"]])
    return out


def process_upload(job_id: str, path: Path, vocab_on: bool):
    """Background job: every frame through MediaPipe -> cut into words with the live
    hands-up / hands-down logic -> recognise each word. Progress in Models.jobs[job_id]."""
    job = Models.jobs[job_id]
    sc = CFG["sign"]

    fps, n = video_info(str(path))
    job["frames_total"] = n
    lock = threading.Lock()

    def on_frame():                            # called by every MediaPipe thread
        with lock:
            job["frames_done"] += 1
            job["progress"] = round(min(job["frames_done"] / n, 1.0), 3) if n else None

    job["state"] = "processing"
    Models.recording.add("upload-" + job_id)
    try:
        box = framing_box(path)
        job["crop"] = box
        times, kp, mask, w, h = extract_parallel(str(path), workers=mp_workers(),
                                                 max_s=CFG["upload"]["max_s"], on_frame=on_frame,
                                                 crop=box)
        job["state"] = "recognising"
        job["overlay"] = _overlay_frames(times, kp, mask)
        job["size"], job["duration_s"] = [w, h], round(float(times[-1]), 2) if len(times) else 0
        if hand_fraction(mask) == 0:
            raise LookupError("no hands")
        segs = segment_frames(times, kp, mask, sc, sc["pad_before_s"], sc["pad_after_s"])
        whole = not segs
        if whole:                              # hands never raised above the elbows:
            segs = [{"i0": 0, "i1": len(times), "t0": float(times[0]),     # use the whole video
                     "t1": float(times[-1]), "reason": "whole_video"}]
        results = []
        for sg in segs:
            sl = slice(sg["i0"], sg["i1"])
            kp30, m30 = resample_to_fps(times[sl], kp[sl], mask[sl], sc["fps"])
            res = finish_result(recognize_safe(kp30, m30, w, h), hand_fraction(mask[sl]), vocab_on)
            res.update({"start_s": round(sg["t0"], 2), "end_s": round(sg["t1"], 2),
                        "reason": sg["reason"], "frames_video": sg["i1"] - sg["i0"]})
            results.append(res)
        if all(r["empty"] for r in results) and (whole or hand_fraction(mask) < sc["min_hand_frac"]):
            raise LookupError("no hands")
        job.update({"results": results, "state": "done", "progress": 1.0})
        log.info("upload %s: %d words: %s", job_id, len(results), [r["text"] for r in results])
    except VideoTooLong:
        job.update({"state": "error", "error": "too_long",
                    "message": f"The video is too long: the limit is {CFG['upload']['max_s']} seconds."})
    except LookupError:
        job.update({"state": "error", "error": "no_hands",
                    "message": "No fingerspelling hands were found in this video. Show both hands, "
                               "upper body visible, good light."})
    except IOError as e:
        job.update({"state": "error", "error": "wrong_format",
                    "message": f"This file could not be read as a video ({e}). Use mp4, webm or mov."})
    except Exception as e:                     # noqa: BLE001
        log.exception("upload processing failed")
        job.update({"state": "error", "error": "failed", "message": f"Processing failed: {e}"})
    finally:
        Models.recording.discard("upload-" + job_id)


def _job(job_id: str) -> dict:
    job = Models.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown upload")
    return job


@app.post("/api/upload_video")
async def upload_video(file: UploadFile, vocab: int = 0):
    """Save the uploaded video (data/cache/uploads/, local only) and start processing it."""
    uc = CFG["upload"]
    ext = Path(file.filename or "").suffix.lower()
    if ext not in uc["formats"]:
        return JSONResponse({"error": "wrong_format", "message":
                             f"Wrong file type '{ext or '?'}': use {', '.join(uc['formats'])}."},
                            status_code=415)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    path = UPLOAD_DIR / f"{job_id}{ext}"
    size = 0
    with open(path, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > uc["max_mb"] * 2**20:
                f.close()
                path.unlink(missing_ok=True)
                return JSONResponse({"error": "too_large", "message":
                                     f"The file is larger than {uc['max_mb']} MB."}, status_code=413)
            f.write(chunk)
    # keep only the 10 newest uploads (videos with faces should not pile up)
    for old in list(Models.jobs)[:-9]:
        Path(Models.jobs.pop(old)["path"]).unlink(missing_ok=True)
        (UPLOAD_DIR / f"{old}.webm").unlink(missing_ok=True)
    Models.jobs[job_id] = {"id": job_id, "path": str(path), "name": file.filename, "state": "queued",
                           "progress": 0.0, "frames_done": 0, "frames_total": 0, "results": []}
    Models.upload_pool.submit(process_upload, job_id, path, bool(vocab))
    return {"job": job_id}


@app.get("/api/upload/{job_id}")
def upload_status(job_id: str):
    job = _job(job_id)
    return {k: v for k, v in job.items() if k not in ("path", "overlay")}


@app.get("/api/upload/{job_id}/overlay")
def upload_overlay(job_id: str):
    return {"frames": _job(job_id).get("overlay", []), "size": _job(job_id).get("size")}


@app.get("/api/upload/{job_id}/video")
def upload_video_file(job_id: str):
    path = Path(_job(job_id)["path"])
    media = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime"}[path.suffix]
    return FileResponse(path, media_type=media)


@app.get("/api/upload/{job_id}/video.webm")
def upload_video_webm(job_id: str):
    """Chrome cannot play every mp4/mov (e.g. MPEG-4 Part 2): a re-encoded WebM copy."""
    src = Path(_job(job_id)["path"])
    dst = UPLOAD_DIR / f"{job_id}.webm"
    if not dst.exists():
        convert_to_webm(src, dst)
    return FileResponse(dst, media_type="video/webm")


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
    port = int(os.environ.get("DEMO_PORT", CFG["server"]["port"]))   # tests use another port
    uvicorn.run(app, host=CFG["server"]["host"], port=port, log_level="info")
