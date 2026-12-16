"""Speech -> text for the hearing person: VAD (voice activity detection) + Whisper.

VAD = a small detector that says, for every 30 ms of audio, "speech" or "no speech".
We use it to cut the microphone stream into phrases, so Whisper only runs on speech
(Whisper on silence/noise is slow and invents words).

Order tried (configs/demo.yaml speech.vad_order): webrtcvad, Silero VAD, a simple energy
threshold. The one in use is logged and shown in /api/health.

Whisper: faster-whisper (int8, CPU). Language is auto-detected but limited to the
languages in the config (English + Hindi).
"""
import logging
import time

import numpy as np

log = logging.getLogger("demo.speech")
SR = 16000


# ------------------------------------------------------------------ VAD
class EnergyVAD:
    """Fallback: a frame is speech if its RMS loudness is above a threshold."""
    name = "energy"

    def __init__(self, threshold: float):
        self.threshold = threshold

    def is_speech(self, frame: np.ndarray) -> bool:
        return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2))) > self.threshold


class WebRtcVAD:
    name = "webrtcvad"

    def __init__(self, aggressiveness: int):
        import webrtcvad
        self.vad = webrtcvad.Vad(aggressiveness)

    def is_speech(self, frame: np.ndarray) -> bool:
        pcm = (np.clip(frame, -1, 1) * 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm, SR)


class SileroVAD:
    """Silero VAD through torch.hub cache only (no download at run time)."""
    name = "silero"

    def __init__(self):
        from pathlib import Path

        import torch
        self.torch = torch
        repo = Path(torch.hub.get_dir()) / "snakers4_silero-vad_master"
        if not repo.exists():                    # offline app: never download here
            raise FileNotFoundError(f"Silero VAD not in the torch hub cache ({repo})")
        self.model, _ = torch.hub.load(str(repo), "silero_vad", source="local")

    def is_speech(self, frame: np.ndarray) -> bool:
        # Silero wants 512-sample windows at 16 kHz; pad / cut the 30 ms frame
        x = np.zeros(512, np.float32)
        x[:min(512, len(frame))] = frame[:512]
        return float(self.model(self.torch.from_numpy(x), SR)) > 0.5


def make_vad(cfg: dict):
    """First VAD in cfg['vad_order'] that loads."""
    for name in cfg["vad_order"]:
        try:
            if name == "webrtcvad":
                vad = WebRtcVAD(cfg["webrtc_aggressiveness"])
            elif name == "silero":
                vad = SileroVAD()
            else:
                vad = EnergyVAD(cfg["energy_threshold"])
            log.info("VAD in use: %s", vad.name)
            return vad
        except Exception as e:                       # noqa: BLE001 - try the next one
            log.warning("VAD %s failed to load: %s", name, e)
    return EnergyVAD(cfg["energy_threshold"])


# ------------------------------------------------------------------ Whisper
class Transcriber:
    """faster-whisper (fallback: openai-whisper base). transcribe(audio) -> (text, language)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.languages = cfg.get("languages", ["en", "hi"])
        self.backend = None
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(cfg["whisper_model"], device="cpu",
                                      compute_type=cfg["whisper_compute"],
                                      cpu_threads=cfg["whisper_threads"],
                                      download_root=cfg["model_dir"],
                                      local_files_only=True)        # offline: no downloads
            self.backend = f"faster-whisper {cfg['whisper_model']} {cfg['whisper_compute']}"
        except Exception as e:                                       # noqa: BLE001
            log.warning("faster-whisper failed (%s); trying openai-whisper base", e)
            import whisper
            self.model = whisper.load_model("base", download_root=cfg["model_dir"])
            self.backend = "openai-whisper base"
        log.info("STT in use: %s", self.backend)
        self.warm_up()

    def warm_up(self):
        t = time.time()
        self.transcribe(np.zeros(SR // 2, np.float32), language="en")
        log.info("whisper warm-up %.1f s", time.time() - t)

    def detect_language(self, audio: np.ndarray) -> str:
        """Most likely language among self.languages."""
        if not self.backend.startswith("faster"):
            return self.languages[0]
        try:
            _, _, probs = self.model.detect_language(audio)
            probs = dict(probs)
            return max(self.languages, key=lambda l: probs.get(l, 0.0))
        except Exception as e:                                       # noqa: BLE001
            log.warning("language detection failed: %s", e)
            return self.languages[0]

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> tuple[str, str]:
        if language is None:
            language = self.detect_language(audio)
        if self.backend.startswith("faster"):
            segs, _ = self.model.transcribe(audio, language=language, beam_size=1,
                                            condition_on_previous_text=False,
                                            without_timestamps=True, vad_filter=False,
                                            temperature=0.0)
            text = " ".join(s.text.strip() for s in segs).strip()
        else:
            text = self.model.transcribe(audio, language=language, fp16=False)["text"].strip()
        return text, language


# ------------------------------------------------------------------ phrase segmentation
class PhraseSegmenter:
    """Cuts a stream of 16 kHz float audio into phrases using the VAD.

    push(chunk) returns a list of events:
      ("start", None)          a phrase started
      ("partial", audio)       time for a partial caption (every partial_every_s)
      ("final", audio)         the phrase ended (silence) -> final caption
    """

    def __init__(self, cfg: dict, vad):
        self.cfg, self.vad = cfg, vad
        self.frame = int(SR * cfg["frame_ms"] / 1000)
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32)           # not yet VAD-checked samples
        self.pre = []                                # recent frames before a phrase starts
        self.phrase = []                             # frames of the current phrase
        self.in_phrase = False
        self.voiced_run = 0
        self.silence_run = 0
        self.last_partial = 0.0

    def ptt(self, down: bool) -> list:
        """Push-to-talk (backup if the VAD misbehaves): while the button is held, ALL audio
        is one phrase; releasing it ends the phrase. Returns events like push()."""
        if down:
            self.reset()
            self.forced, self.in_phrase, self.phrase = True, True, []
            return [("start", None)]
        if not getattr(self, "forced", False):
            return []
        self.forced = False
        audio = np.concatenate(self.phrase) if self.phrase else np.zeros(0, np.float32)
        self.reset()
        if len(audio) / SR >= self.cfg["min_phrase_s"]:
            return [("final", audio)]
        return [("drop", None)]

    def push(self, chunk: np.ndarray) -> list:
        events = []
        if getattr(self, "forced", False):           # push-to-talk: no VAD, keep everything
            self.buf = np.concatenate([self.buf, chunk.astype(np.float32)])
            n = len(self.buf) // self.frame * self.frame
            self.phrase += [self.buf[i:i + self.frame] for i in range(0, n, self.frame)]
            self.buf = self.buf[n:]
            dur = len(self.phrase) * self.cfg["frame_ms"] / 1000
            if dur - self.last_partial >= self.cfg["partial_every_s"]:
                self.last_partial = dur
                events.append(("partial", np.concatenate(self.phrase)))
            if dur >= 30:                             # safety limit
                return events + self.ptt(False)
            return events
        self.buf = np.concatenate([self.buf, chunk.astype(np.float32)])
        fdur = self.cfg["frame_ms"] / 1000
        while len(self.buf) >= self.frame:
            f, self.buf = self.buf[:self.frame], self.buf[self.frame:]
            speech = self.vad.is_speech(f)
            if not self.in_phrase:
                self.pre.append(f)
                self.pre = self.pre[-10:]                # keep 0.3 s before the start
                self.voiced_run = self.voiced_run + 1 if speech else 0
                if self.voiced_run >= self.cfg["start_frames"]:
                    self.in_phrase, self.phrase, self.silence_run = True, list(self.pre), 0
                    self.last_partial = 0.0
                    events.append(("start", None))
                continue
            self.phrase.append(f)
            self.silence_run = 0 if speech else self.silence_run + 1
            dur = len(self.phrase) * fdur
            if self.silence_run * fdur >= self.cfg["end_silence_s"] or dur >= self.cfg["max_phrase_s"]:
                audio = np.concatenate(self.phrase)
                self.in_phrase, self.phrase, self.voiced_run, self.pre = False, [], 0, []
                if dur >= self.cfg["min_phrase_s"]:
                    events.append(("final", audio))
                else:
                    events.append(("drop", None))
            elif dur - self.last_partial >= self.cfg["partial_every_s"]:
                self.last_partial = dur
                events.append(("partial", np.concatenate(self.phrase)))
        return events
