"""Make the fake camera / microphone files for the end-to-end browser tests.

Chromium can use a file instead of a real webcam/mic:
  --use-file-for-fake-video-capture=clip.y4m   (y4m = raw, uncompressed video frames)
  --use-file-for-fake-audio-capture=speech.wav

Video: a test-set clip (standard split) letter-boxed into 640x480, with 1.5 s of empty
(black) frames before and 2 s after, so the app sees "no hands -> hands -> no hands",
exactly like a person raising and lowering their hands.
Audio: a short English sentence spoken by pyttsx3 (offline), with silence around it, and a
silent WAV (so the sign tests are not disturbed by Chromium's default beeping fake mic).

Files go to data/cache/e2e_media/ (derived from ISL-FS videos: never committed).

    python -m tools.make_e2e_media --uids Azzs12Fapes_seg000 hVk5kRmbmiE_seg004 pjZl_1NeN4c_seg007
"""
import argparse
import json
import wave
from pathlib import Path

import cv2
import numpy as np

OUT = Path("data/cache/e2e_media")
W, H = 640, 480
FPS_NUM, FPS_DEN = 30000, 1001                # 29.97 fps like the ISL-FS videos
SENTENCE = "Hello, your token number is twenty five. Please wait at counter three."


def letterbox(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    out = np.zeros((H, W, 3), np.uint8)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def write_y4m(path: Path, frames: list) -> None:
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{W} H{H} F{FPS_NUM}:{FPS_DEN} Ip A1:1 C420jpeg\n".encode())
        for fr in frames:
            f.write(b"FRAME\n")
            f.write(cv2.cvtColor(fr, cv2.COLOR_BGR2YUV_I420).tobytes())


def make_video(uid: str, pre_s: float = 1.5, post_s: float = 2.0) -> Path:
    cap = cv2.VideoCapture(f"data/raw/isl_fs/videos/{uid}.mp4")
    clip = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        clip.append(letterbox(fr))
    assert clip, f"no frames in {uid}"
    black = np.zeros((H, W, 3), np.uint8)
    fps = FPS_NUM / FPS_DEN
    frames = [black] * int(pre_s * fps) + clip + [black] * int(post_s * fps)
    out = OUT / f"{uid}.y4m"
    write_y4m(out, frames)
    return out


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path):
    with wave.open(str(path)) as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        a = np.frombuffer(w.readframes(n), np.int16).astype(np.float32) / 32768
    return (a.reshape(-1, ch).mean(1) if ch > 1 else a), sr


def make_audio() -> tuple[Path, Path]:
    import pyttsx3
    raw = OUT / "sentence_raw.wav"
    eng = pyttsx3.init()
    eng.setProperty("rate", 150)
    eng.save_to_file(SENTENCE, str(raw.resolve()))
    eng.runAndWait()
    import time
    for _ in range(50):                      # the espeak driver may finish writing a bit later
        if raw.exists() and raw.stat().st_size > 1000:
            break
        time.sleep(0.1)
    time.sleep(0.5)
    a, sr = read_wav(raw)
    # resample to 48 kHz (the usual capture rate) and add silence: 1 s before, 4 s after
    t_new = np.arange(0, len(a) / sr, 1 / 48000)
    a48 = np.interp(t_new, np.arange(len(a)) / sr, a) * 0.8
    sil = lambda s: np.zeros(int(48000 * s), np.float32)
    speech = OUT / "sentence.wav"
    write_wav(speech, np.concatenate([sil(1.0), a48, sil(4.0)]), 48000)
    silent = OUT / "silence.wav"
    write_wav(silent, sil(5.0), 48000)
    return speech, silent


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"sentence": SENTENCE, "videos": {}}
    for uid in args.uids:
        info["videos"][uid] = str(make_video(uid))
        print("video", info["videos"][uid])
    blank = OUT / "blank.y4m"                # empty camera (for the speech-only test)
    write_y4m(blank, [np.zeros((H, W, 3), np.uint8)] * 30)
    info["blank_video"] = str(blank)
    speech, silent = make_audio()
    info["speech_wav"], info["silent_wav"] = str(speech), str(silent)
    json.dump(info, open(OUT / "media.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uids", nargs="+", default=["Azzs12Fapes_seg000", "hVk5kRmbmiE_seg004",
                                                 "pjZl_1NeN4c_seg007"])
    main(p.parse_args())
