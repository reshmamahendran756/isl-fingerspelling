"""Frame-level letter labels from the official ISL-FS letter annotations (optional targets).

The ISL-FS authors marked, for every segment, the frame where each letter starts and the
frame where the next one starts (`data/raw/isl_fs_official/letter_annotations.json`,
from the ICPR 2026 ISL-FS-Dense paper). This gives a label for every frame:
"in this frame the signer is showing letter x". CTC does not need it (CTC only needs the
word), but a model can use it as extra supervision ("frame + word" in their paper).

Switched by the config flag `data.letter_labels` (default false). When it is on, every
sample from ISLFSDataset also carries `frame_y` (T,) and the batch carries
`batch["frame_y"]` (B, T_max). Frames without a label get IGNORE (-100, the value
torch.nn.CrossEntropyLoss skips by default):
  - frames after the last annotated letter (the annotation ends early in some clips),
  - letters that are not in our vocabulary (digits, '.', '-', '('),
  - padding.
NOTE: no training loss uses these labels yet. Loading them is the only thing done here.
"""
import json
from pathlib import Path

import numpy as np

from src.data.text import CHAR_TO_ID

IGNORE = -100
DEFAULT_PATH = Path("data/raw/isl_fs_official/letter_annotations.json")


def load_letter_annotations(path=DEFAULT_PATH) -> dict:
    """uid -> list of {"letter", "start_frame", "end_frame"} (in spelling order)."""
    return json.load(open(path))


def frame_targets(letters: list[dict], n_frames: int) -> np.ndarray:
    """One class id per frame (IGNORE where there is no usable label).

    A letter covers frames start_frame .. end_frame - 1 (end_frame is where the next letter
    starts, see the dataset card). The last letter also gets its end_frame if that frame
    still exists, so the final hold is not lost."""
    y = np.full(n_frames, IGNORE, dtype=np.int64)
    for i, seg in enumerate(letters):
        cls = CHAR_TO_ID.get(seg["letter"].lower(), IGNORE)        # space -> 1, a-z -> 2..27
        end = seg["end_frame"] + (1 if i == len(letters) - 1 else 0)
        y[max(seg["start_frame"], 0):min(end, n_frames)] = cls
    return y


def resample_targets(y: np.ndarray, new_len: int) -> np.ndarray:
    """Stretch or shrink frame labels to `new_len` frames (used after the speed
    augmentation). Each new frame takes the label of the nearest original frame, the same
    rule `augment.speed` uses for the missing-mask."""
    if new_len == len(y):
        return y
    t = np.linspace(0, len(y) - 1, new_len)
    return y[np.floor(t + 0.5).astype(int)]
