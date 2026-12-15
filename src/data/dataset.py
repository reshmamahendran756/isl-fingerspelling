"""PyTorch Dataset + DataLoader helpers for ISL-FS keypoints.

    ds = ISLFSDataset(cfg, part="train", augment=True)    # cfg = loaded YAML (configs/base.yaml)
    loader = make_loader(ds, batch_size=32, shuffle=True)
    for batch in loader:
        batch["x"]        (B, T_max, F) float   per-frame features, 0 after the end
        batch["x_lens"]   (B,)  long             real number of frames per sample
        batch["mask"]     (B, T_max, 54) bool    which keypoints are present
        batch["y"]        (B, L_max) long        label ids (0-padded; 0 is never a label)
        batch["y_lens"]   (B,)  long             real label lengths
        batch["text"], batch["uid"]              lists of strings
        batch["frame_y"]  (B, T_max) long        only if data.letter_labels is true: one
                                                 letter id per frame, -100 = no label
                                                 (see src/data/letter_labels.py)

Caching: cleaning + normalising (swap fix, interpolation, normalisation) is done once for
all videos and saved in data/cache/preprocessed/isl_fs_<fingerprint>.npz. The
fingerprint covers the preprocessing settings AND the code of preprocess.py, so a change
in either makes a new cache instead of silently using stale data. Features (and
augmentations for training) are computed on the fly from the cached keypoints: cheap.
"""
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data import preprocess
from src.data import letter_labels
from src.data.augment import augment_features, augment_keypoints
from src.data.preprocess import PreprocessConfig, clean_and_normalize, frame_features
from src.data.text import clean_text, ctc_min_frames, encode


def cache_path(cfg: dict, pcfg: PreprocessConfig) -> Path:
    """Cache file name = hash of the preprocessing settings + preprocess.py source code."""
    key = json.dumps(pcfg.as_dict(), sort_keys=True) + inspect.getsource(preprocess)
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return Path(cfg["data"]["cache_dir"]) / f"isl_fs_{digest}.npz"


def build_cache(cfg: dict, pcfg: PreprocessConfig) -> Path:
    """Clean + normalise every .npz once; save arrays and per-video statistics."""
    out = cache_path(cfg, pcfg)
    if out.exists():
        return out
    arrays, stats = {}, []
    files = sorted(Path(cfg["data"]["keypoint_dir"]).glob("*.npz"))
    for f in tqdm(files, desc="preprocessing (once)"):
        d = dict(np.load(f))
        coords, mask, s = clean_and_normalize(d, pcfg)
        uid = str(d["uid"])
        arrays[f"{uid}|coords"] = coords
        arrays[f"{uid}|mask"] = mask
        stats.append({"uid": uid, **s})
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    pd.DataFrame(stats).to_csv(out.with_suffix(".stats.csv"), index=False)
    json.dump(pcfg.as_dict(), open(out.with_suffix(".config.json"), "w"), indent=1)
    return out


def load_cache(path: Path) -> dict:
    """uid -> (coords, mask), all loaded into memory (about 30 MB)."""
    data = np.load(path)
    out = {}
    for key in data.files:
        uid, kind = key.split("|")
        out.setdefault(uid, {})[kind] = data[key]
    return {uid: (v["coords"], v["mask"]) for uid, v in out.items()}


class ISLFSDataset(Dataset):
    """One part ("train", "val" or "test") of a split json file."""

    def __init__(self, cfg: dict, part: str, augment: bool = False, uids: list | None = None):
        self.cfg = cfg
        self.pcfg = PreprocessConfig.from_dict(cfg["preprocess"])
        self.augment = augment
        self.aug_cfg = cfg.get("augment", {})
        split = json.load(open(cfg["data"]["split_file"]))
        self.uids = uids if uids is not None else split[part]
        if augment:
            assert part == "train", "augmentation is for the training set only"

        t0 = time.time()
        self.cache = load_cache(build_cache(cfg, self.pcfg))
        self.load_seconds = time.time() - t0
        missing = [u for u in self.uids if u not in self.cache]
        assert not missing, f"{len(missing)} uids have no keypoints, e.g. {missing[:3]}"

        texts = pd.read_csv(cfg["data"]["annotations"]).set_index("uid")["text"]
        self.text = {u: clean_text(texts[u]) for u in self.uids}
        self.labels = {u: encode(texts[u]) for u in self.uids}
        self._features = {}                       # feature cache for the un-augmented case

        # optional frame-level letter labels (off by default; nothing trains on them yet)
        self.letters = None
        if cfg["data"].get("letter_labels", False):
            ann = letter_labels.load_letter_annotations(
                cfg["data"].get("letter_labels_file", letter_labels.DEFAULT_PATH))
            self.letters = {u: letter_labels.frame_targets(ann[u], len(self.cache[u][0]))
                            for u in self.uids}

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, i):
        uid = self.uids[i]
        coords, mask = self.cache[uid]
        label = self.labels[uid]
        if self.augment:
            # a fresh random generator per sample, drawn from torch's RNG so that
            # torch.manual_seed / DataLoader workers make it reproducible
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
            coords, mask = augment_keypoints(coords, mask, self.aug_cfg, rng,
                                             min_len=ctc_min_frames(label))
            feats = augment_features(frame_features(coords, mask, self.pcfg), self.aug_cfg, rng)
        else:
            if uid not in self._features:
                self._features[uid] = frame_features(coords, mask, self.pcfg)
            feats = self._features[uid]
        item = {"x": torch.from_numpy(feats), "mask": torch.from_numpy(mask.astype(bool)),
                "y": torch.tensor(label, dtype=torch.long), "text": self.text[uid], "uid": uid}
        if self.letters is not None:
            # the speed augmentation may have changed the number of frames
            item["frame_y"] = torch.from_numpy(letter_labels.resample_targets(self.letters[uid], len(feats)))
        return item

    @property
    def feature_dim(self) -> int:
        return preprocess.feature_dim(self.pcfg)


def collate(batch: list[dict]) -> dict:
    """Pad a list of samples to the longest one in the batch."""
    B = len(batch)
    x_lens = torch.tensor([len(b["x"]) for b in batch])
    y_lens = torch.tensor([len(b["y"]) for b in batch])
    T, F, L = int(x_lens.max()), batch[0]["x"].shape[1], int(y_lens.max())
    x = torch.zeros(B, T, F)
    mask = torch.zeros(B, T, batch[0]["mask"].shape[1], dtype=torch.bool)
    y = torch.zeros(B, L, dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, :len(b["x"])] = b["x"]
        mask[i, :len(b["mask"])] = b["mask"]
        y[i, :len(b["y"])] = b["y"]
    out = {"x": x, "x_lens": x_lens, "mask": mask, "y": y, "y_lens": y_lens,
           "text": [b["text"] for b in batch], "uid": [b["uid"] for b in batch]}
    if "frame_y" in batch[0]:
        frame_y = torch.full((B, T), letter_labels.IGNORE, dtype=torch.long)
        for i, b in enumerate(batch):
            frame_y[i, :len(b["frame_y"])] = b["frame_y"]
        out["frame_y"] = frame_y
    return out


def make_loader(ds: ISLFSDataset, batch_size: int = 32, shuffle: bool = False,
                num_workers: int = 0, seed: int = 0) -> DataLoader:
    """DataLoader with our collate function and a seeded shuffle order."""
    g = torch.Generator()
    g.manual_seed(seed)
    # a dataset may bring its own collate function (e.g. the HandReader adapter)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=getattr(ds, "collate_fn", collate),
                      num_workers=num_workers, generator=g)
