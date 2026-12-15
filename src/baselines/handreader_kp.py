"""Adapter: train HandReader-KP (ai-forever/HandReader) on our ISL-FS keypoints and splits.

HandReader (Apache-2.0) is cloned, not copied, into baselines/HandReader:
    git clone https://github.com/ai-forever/HandReader baselines/HandReader
(we used commit 77d390d). Its training code needs Hydra, Neptune, albumentations and
CUDA, and its own top-level package is also called `src`, which clashes with ours. So
instead of running their train.py we load THEIR files directly by file path and reuse
them unchanged:

    src/models/modules/neck_components.py   FeatureMapExtractorModel, MLP (+ ConvModule)
    src/models/modules/head.py              RNNHead (2-layer BiGRU + linear)
    src/data/data_utils.py                  Preprocessing (per-clip mean/std, NaN -> 0)
    src/data/KP/augmentations.py            Resample, SpatialAffine, TemporalMask, SpatialMask
    data/symmetry.csv                       left/right point pairs for the flip augmentation

Only three small pieces are re-written here (each marked "as in HandReader <file>"):
the 3-line model wrapper MLP_LSTM_FE, the 3-line `flip` function, and the list of
augmentations with their settings (dataset_KP.py, KP_Datamodule.__init__). Their
augmentations subclass albumentations' BasicTransform; instead of installing
albumentations (it brings opencv-python-headless, which can clash with our opencv-python
that MediaPipe needs) we give them a 20-line stand-in with the same behaviour: apply the
transform with probability p, with parameters from get_params().

Input: the same 54 MediaPipe points as HandReader's KP model ("hand" + "pose" columns:
left hand 21, right hand 21, pose 12,14,16,18,20,22,11,13,15,17,19,21), x/y/z, read from
our raw keypoint files (NaN = missing). None of OUR preprocessing is used: no swap fix,
no interpolation, no shoulder normalisation, no two-hand features, no hand dropout.

What differs from the original HandReader setup (also listed in configs/handreader_kp.yaml):
  * vocabulary: our 28 symbols (blank, space, a-z) instead of their ChicagoFSWild set
  * splits, seeds and the test protocol are ours (best val CER checkpoint, greedy + beam)
"""
import importlib.util
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data.text import clean_text, encode

HR_ROOT = Path("baselines/HandReader")
# Our point index (0..53) for each HandReader point, in HandReader's order.
# Ours: 0-20 left hand, 21-41 right hand, 42-53 = pose 11..22.
HR_POSE_ORDER = [12, 14, 16, 18, 20, 22, 11, 13, 15, 17, 19, 21]
HR_NAMES = ([f"left_hand_{i}" for i in range(21)] + [f"right_hand_{i}" for i in range(21)]
            + [f"pose_{p}" for p in HR_POSE_ORDER])
OUR_INDEX = list(range(42)) + [42 + (p - 11) for p in HR_POSE_ORDER]


# ------------------------------------------------- loading HandReader's own files
def _load_module(name: str, rel_path: str):
    """Import one HandReader .py file under a private name (avoids the `src` clash)."""
    path = HR_ROOT / rel_path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Clone HandReader first: "
                                "git clone https://github.com/ai-forever/HandReader baselines/HandReader")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BasicTransform:
    """Stand-in for albumentations.core.transforms_interface.BasicTransform (v1.4):
    t(image=x) applies t.apply(x, **t.get_params()) with probability p."""

    def __init__(self, always_apply: bool = False, p: float = 0.5):
        self.always_apply, self.p = always_apply, p

    def __call__(self, *, image, force_apply: bool = False):
        if force_apply or self.always_apply or random.random() < self.p:
            return {"image": self.apply(image, **self.get_params())}
        return {"image": image}


class Compose:
    """Stand-in for albumentations.Compose: apply the transforms one after the other."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, *, image):
        for t in self.transforms:
            image = t(image=image)["image"]
        return {"image": image}


def _load_augmentations():
    """HandReader's augmentations.py, with our BasicTransform in place of albumentations'."""
    for name in ("albumentations", "albumentations.core", "albumentations.core.transforms_interface"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["albumentations.core.transforms_interface"].BasicTransform = BasicTransform
    return _load_module("handreader_augmentations", "src/data/KP/augmentations.py")


def train_transforms():
    """As in HandReader dataset_KP.py, KP_Datamodule.__init__ (same settings)."""
    A = _load_augmentations()
    return Compose([
        A.Resample(sample_rate=(0.5, 1.5), p=0.8),
        A.SpatialAffine(scale=(0.8, 1.2), shear=(-0.15, 0.15), shift=(-0.1, 0.1),
                        degree=(-30, 30), p=0.75),
        A.TemporalMask(size=(0.2, 0.4), mask_value=0.0, p=0.5),
        A.SpatialMask(size=(0.05, 0.1), mask_value=0.0, mode="relative", p=0.5),  # a no-op in their code
    ])


def flip(data: torch.Tensor, flip_array) -> torch.Tensor:
    """As in HandReader dataset_KP.py `flip`: mirror x and swap left/right points."""
    data[:, :, 0] = -data[:, :, 0]
    return data[:, flip_array]


def flip_array() -> np.ndarray:
    """As in HandReader CustomDataset.__init__: index of each point's mirror partner."""
    sym = pd.read_csv(HR_ROOT / "data/symmetry.csv").set_index("id")
    names = np.array(HR_NAMES)
    partners = np.asarray(sym.loc[names]["corresponding_id"].values, dtype=str)  # (newer pandas: Arrow strings)
    return np.where(names[:, None] == partners[None, :])[1]


# ---------------------------------------------------------------------- model
class HandReaderKP(nn.Module):
    """As in HandReader src/models/KP/models.py MLP_LSTM_FE, with the sizes of their
    configs/kp_*.yaml: FeatureMapExtractor(54 -> 144) -> MLP(144 -> 512 -> 512, + conv
    module) -> BiGRU(512, 2 layers) -> linear. Their model ignores the clip lengths
    (padding frames go through the network), so we evaluate with batch size 1, as their
    tester does."""

    def __init__(self, in_dim: int, num_classes: int, fe_out: int = 144, mlp_hidden: int = 512,
                 mlp_out: int = 512, rnn_hidden: int = 512, rnn_layers: int = 2):
        super().__init__()
        neck = _load_module("handreader_neck", "src/models/modules/neck_components.py")
        head = _load_module("handreader_head", "src/models/modules/head.py")
        self.fe = neck.FeatureMapExtractorModel(num_keypoints=in_dim, out_dim=fe_out)
        self.mlp = neck.MLP(input_dim=fe_out, hidden_dim=mlp_hidden, output_dim=mlp_out)
        self.decoder = head.RNNHead(input_dim=mlp_out, hidden_dim=rnn_hidden, num_layers=rnn_layers,
                                    num_classes=num_classes, bidirectional=True)

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> torch.Tensor:
        """x (B, T, 54, 3) -> log-probabilities (B, T, C). x_lens is not used (see above)."""
        return self.decoder(self.mlp(self.fe(x))).log_softmax(dim=-1)


# -------------------------------------------------------------------- dataset
class HandReaderKPDataset(torch.utils.data.Dataset):
    """One part of our split, prepared the HandReader way:
    raw keypoints -> their Preprocessing -> (train only) flip p=0.5 -> their augmentations."""

    def __init__(self, cfg: dict, part: str, augment: bool = False):
        if augment:
            assert part == "train", "augmentation is for the training set only"
        split = json.load(open(cfg["data"]["split_file"]))
        self.uids = split[part]
        self.augment = augment
        hr = cfg.get("handreader", {})
        self.flip_p = hr.get("flip_aug", 0.5)
        self.transforms = train_transforms() if augment else None
        self.flip_array = flip_array()
        self.pre = _load_module("handreader_data_utils", "src/data/data_utils.py").Preprocessing()
        kp_dir = Path(cfg["data"]["keypoint_dir"])
        self.kp = {}
        for u in self.uids:                                   # about 25 MB for all clips
            d = np.load(kp_dir / f"{u}.npz")
            self.kp[u] = d["kp"][:, OUR_INDEX].astype(np.float32)   # (T, 54, 3), NaN = missing
        texts = pd.read_csv(cfg["data"]["annotations"]).set_index("uid")["text"]
        self.text = {u: clean_text(texts[u]) for u in self.uids}
        self.labels = {u: encode(texts[u]) for u in self.uids}

    def __len__(self):
        return len(self.uids)

    @property
    def feature_dim(self) -> int:
        return len(OUR_INDEX)                                 # number of keypoints (54)

    def __getitem__(self, i):
        uid = self.uids[i]
        x = torch.from_numpy(self.kp[uid].copy())
        # their Preprocessing: normalise per clip (mean / std of each axis), NaN -> 0
        x = self.pre.fill_nans(self.pre.normalize(x))
        if self.augment:
            if np.random.rand() < self.flip_p:
                x = flip(x, self.flip_array)
            x = self.transforms(image=x)["image"]
        return {"x": x.float(), "y": torch.tensor(self.labels[uid], dtype=torch.long),
                "text": self.text[uid], "uid": uid}

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """Pad to the longest clip (zeros), as HandReader's collate_fn."""
        x = nn.utils.rnn.pad_sequence([b["x"] for b in batch], batch_first=True)
        y = nn.utils.rnn.pad_sequence([b["y"] for b in batch], batch_first=True)
        return {"x": x, "x_lens": torch.tensor([len(b["x"]) for b in batch]),
                "y": y, "y_lens": torch.tensor([len(b["y"]) for b in batch]),
                "text": [b["text"] for b in batch], "uid": [b["uid"] for b in batch]}
