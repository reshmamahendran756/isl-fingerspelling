"""Tests for Phase 5: feature column groups and the two-hand-aware Conformer."""
import itertools

import numpy as np
import pytest
import torch

from src.data.feature_groups import feature_groups
from src.data.preprocess import PreprocessConfig, feature_dim, frame_features
from src.data.text import NUM_CLASSES
from src.models import build_model
from src.utils.config import load_config


@pytest.mark.parametrize("use_z,velocity,two_hand", list(itertools.product([False, True], repeat=3)))
def test_feature_groups_match_frame_features(use_z, velocity, two_hand):
    """Give every point a unique value and check each group picks exactly its own points."""
    cfg = PreprocessConfig(use_z=use_z, velocity=velocity, two_hand_features=two_hand)
    D = 3 if use_z else 2
    T = 4
    coords = np.zeros((T, 54, D), np.float32)
    for p in range(54):
        coords[:, p] = 1000 * (p + 1) + np.arange(D)          # point p -> values 1000(p+1)+d
    coords[1:] += np.arange(1, T)[:, None, None] * 0.5        # movement -> non-zero velocity
    mask = np.ones((T, 54), np.uint8)
    feats = frame_features(coords, mask, cfg)
    g = feature_groups(cfg)
    assert feats.shape[1] == feature_dim(cfg) == sum(len(v) for v in g.values())
    assert sorted(i for v in g.values() for i in v) == list(range(feats.shape[1]))
    for name, (a, b) in {"left": (0, 21), "right": (21, 42), "pose": (42, 54)}.items():
        pos = feats[:, g[name][: (b - a) * D]]                 # first half = positions
        assert np.allclose(pos, coords[:, a:b].reshape(T, -1))
        if velocity:
            vel = feats[:, g[name][(b - a) * D:]]
            assert np.allclose(vel[1:], 0.5)
    assert np.allclose(feats[:, g["flags"]], 1.0)              # both hands present
    assert len(g["two_hand"]) == (37 if two_hand else 0)


def _model(**switches):
    cfg = load_config("configs/twohand_conformer.yaml")
    mc = {**cfg["model"], "d_model": 32, "n_layers": 2, "part_dim": 16, "dropout": 0.0, **switches}
    F = feature_dim(PreprocessConfig.from_dict(cfg["preprocess"]))
    torch.manual_seed(0)
    return build_model(mc, F, NUM_CLASSES, cfg["preprocess"]).eval(), F


@pytest.mark.parametrize("part,shared,missing", list(itertools.product([True, False], repeat=3)))
def test_conformer_shapes_and_padding(part, shared, missing):
    """Every switch combination: output (B, T, C) log-probs, and padding does not change
    the real frames."""
    model, F = _model(part_embedding=part, shared_hand_encoder=shared, missing_hand_token=missing)
    x = torch.randn(1, 9, F)
    x[..., -2:] = 1.0                                          # presence flags
    out = model(x, torch.tensor([9]))
    assert out.shape == (1, 9, NUM_CLASSES)
    assert torch.allclose(out.exp().sum(-1), torch.ones(1, 9), atol=1e-5)
    padded = torch.cat([x, torch.randn(1, 6, F)], dim=1)       # 6 frames of junk padding
    assert torch.allclose(out, model(padded, torch.tensor([9]))[:, :9], atol=1e-5)


def test_missing_hand_token_ignores_lost_hand():
    """With the token on, a frame whose left-hand flag is 0 gives the same output whatever
    numbers sit in the left-hand columns; with it off, those numbers matter."""
    from src.data.feature_groups import feature_groups as fg
    cfg = load_config("configs/twohand_conformer.yaml")
    left = fg(PreprocessConfig.from_dict(cfg["preprocess"]))["left"]
    for token_on in (True, False):
        model, F = _model(missing_hand_token=token_on)
        x = torch.randn(1, 6, F)
        x[..., -2:] = 1.0
        x[0, 2, -2] = 0.0                                      # left hand lost in frame 2
        y = x.clone()
        y[0, 2, left] = torch.randn(len(left))                 # different junk in its columns
        same = torch.allclose(model(x, torch.tensor([6])), model(y, torch.tensor([6])), atol=1e-6)
        assert same == token_on


def test_conformer_frame_head():
    model, F = _model(frame_head=True)
    lp, frame_logits = model(torch.randn(2, 7, F), torch.tensor([7, 4]), return_frame=True)
    assert lp.shape == frame_logits.shape == (2, 7, NUM_CLASSES)
