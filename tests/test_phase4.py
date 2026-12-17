"""Tests for Phase 4: baseline model, baseline config, leak check, result aggregation."""
import pandas as pd
import pytest
import torch

from src.aggregate_results import summarise
from src.data.preprocess import PreprocessConfig, feature_dim
from src.data.text import NUM_CLASSES
from src.models import build_model
from src.train import SPLITS, leak_check, setup_run
from src.utils.config import load_config


def test_mlp_bilstm_shapes_and_padding():
    """Output is (B, T, C) log-probabilities, and padding does not change real frames."""
    torch.manual_seed(0)
    cfg = {"name": "mlp_bilstm", "mlp_dim": 32, "mlp_layers": 2, "lstm_hidden": 16,
           "lstm_layers": 2, "dropout": 0.0}
    model = build_model(cfg, 10, NUM_CLASSES).eval()
    x = torch.randn(1, 7, 10)
    out = model(x, torch.tensor([7]))
    assert out.shape == (1, 7, NUM_CLASSES)
    assert torch.allclose(out.exp().sum(-1), torch.ones(1, 7), atol=1e-5)
    padded = torch.cat([x, torch.zeros(1, 5, 10)], dim=1)          # 5 frames of padding
    out_pad = model(padded, torch.tensor([7]))
    assert torch.allclose(out, out_pad[:, :7], atol=1e-5)


def test_baseline_config_is_baseline_mode():
    """Baseline: normalisation on; two-hand features, swap fix, interpolation, hand dropout off."""
    cfg = load_config("configs/baseline_mlp.yaml")
    p = cfg["preprocess"]
    assert p["normalize"] and not p["two_hand_features"]
    assert not p["swap_fix"] and not p["interpolate"]
    assert cfg["augment"]["hand_dropout"]["p"] == 0.0
    # 54 points x 2 (x, y) positions + velocities + 2 hand flags
    assert feature_dim(PreprocessConfig.from_dict(p)) == 54 * 2 * 2 + 2


@pytest.mark.parametrize("split", SPLITS)
def test_leak_check_passes_on_our_splits(split):
    cfg = setup_run(load_config("configs/baseline_mlp.yaml"), split, 0)
    leak_check(cfg)


def test_leak_check_catches_test_signer_in_train(tmp_path):
    """Put one test segment into train: the check must fail."""
    import json
    cfg = setup_run(load_config("configs/baseline_mlp.yaml"), "signer_independent_fold1", 0)
    split = json.load(open(cfg["data"]["split_file"]))
    split["train"].append(split["test"][0])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(split))
    cfg["data"]["split_file"] = str(bad)
    with pytest.raises(AssertionError):
        leak_check(cfg)


def test_leak_check_refuses_realworld():
    cfg = setup_run(load_config("configs/baseline_mlp.yaml"), "standard", 0)
    cfg["data"]["keypoint_dir"] = "data/realworld/keypoints"
    with pytest.raises(AssertionError):
        leak_check(cfg)


def test_summarise_mean_std_and_fold_average():
    rows = []
    for seed in (0, 1, 2):
        rows.append({"model": "m", "split": "standard", "seed": seed,
                     "cer_greedy": 0.1 + 0.01 * seed, "cer_beam": 0.1})
        for k, fold in enumerate(("signer_independent_fold1", "signer_independent_fold2",
                                  "signer_independent_fold3")):
            rows.append({"model": "m", "split": fold, "seed": seed,
                         "cer_greedy": 0.2 + 0.1 * k, "cer_beam": 0.2 + 0.1 * k + 0.01 * seed})
    s = summarise(pd.DataFrame(rows)).set_index(["split", "decoding"])
    assert s.loc[("standard", "greedy"), "cer_mean"] == pytest.approx(0.11)
    assert s.loc[("standard", "greedy"), "cer_std"] == pytest.approx(0.01)
    si = s.loc[("signer_independent (mean of 3 folds)", "beam")]
    assert si["cer_mean"] == pytest.approx(0.31)            # mean of 0.3, 0.31, 0.32
    assert si["cer_std"] == pytest.approx(0.01)
    assert bool(si["complete"])


# ------------------------------------------------------------ HandReader adapter
HR = pytest.mark.skipif(not __import__("pathlib").Path("baselines/HandReader/src").exists(),
                        reason="HandReader not cloned into baselines/HandReader")


@pytest.mark.data
@HR
def test_handreader_flip_map_is_a_mirror():
    """Flipping twice = identity; left hand <-> right hand; pose 11 <-> pose 12."""
    import numpy as np
    from src.baselines.handreader_kp import HR_NAMES, flip_array
    fa = flip_array()
    assert (fa[fa] == np.arange(len(fa))).all()
    assert HR_NAMES[fa[HR_NAMES.index("left_hand_8")]] == "right_hand_8"
    assert HR_NAMES[fa[HR_NAMES.index("pose_11")]] == "pose_12"


@pytest.mark.data
@HR
def test_handreader_model_output_shape():
    from src.baselines.handreader_kp import HandReaderKP
    model = HandReaderKP(54, NUM_CLASSES, fe_out=16, mlp_hidden=32, mlp_out=32, rnn_hidden=16).eval()
    out = model(torch.randn(2, 30, 54, 3), torch.tensor([30, 20]))
    assert out.shape == (2, 30, NUM_CLASSES)
    assert torch.allclose(out.exp().sum(-1), torch.ones(2, 30), atol=1e-5)


# ------------------------------------------------------------ official files (2026-12-15)
OFFICIAL = pytest.mark.skipif(not __import__("pathlib").Path("data/raw/isl_fs_official").exists(),
                              reason="run python -m src.data.download --official-only")


def test_frame_targets_and_resample():
    from src.data.letter_labels import IGNORE, frame_targets, resample_targets
    letters = [{"letter": "a", "start_frame": 0, "end_frame": 2},
               {"letter": "-", "start_frame": 2, "end_frame": 3},       # not in vocab -> ignore
               {"letter": "b", "start_frame": 3, "end_frame": 4}]       # last letter keeps frame 4
    y = frame_targets(letters, 7)
    assert y.tolist() == [2, 2, IGNORE, 3, 3, IGNORE, IGNORE]
    assert resample_targets(y, 7) is y
    assert len(resample_targets(y, 14)) == 14 and resample_targets(y, 14)[0] == 2


@pytest.mark.data
@OFFICIAL
def test_official_signer_split_has_no_leak_with_official_ids():
    cfg = setup_run(load_config("configs/baseline_mlp.yaml"), "official_signer", 0)
    leak_check(cfg)
    import json
    split = json.load(open(cfg["data"]["split_file"]))
    assert split["test_signer"] == ["signer_02"]


@pytest.mark.data
@OFFICIAL
def test_dataset_letter_labels_flag():
    """Off by default; when on, every frame has a label or IGNORE, also after augmentation."""
    from src.data.dataset import ISLFSDataset, make_loader
    cfg = setup_run(load_config("configs/baseline_mlp.yaml"), "standard", 0)
    assert cfg["data"]["letter_labels"] is False
    assert "frame_y" not in ISLFSDataset(cfg, "val")[0]
    cfg["data"]["letter_labels"] = True
    torch.manual_seed(0)
    ds = ISLFSDataset(cfg, "train", augment=True)
    batch = next(iter(make_loader(ds, 4, shuffle=True)))
    assert batch["frame_y"].shape == batch["x"].shape[:2]
    for i, n in enumerate(batch["x_lens"].tolist()):
        assert (batch["frame_y"][i, n:] == -100).all()               # padding is ignored
        assert (batch["frame_y"][i, :n] != -100).float().mean() > 0.5


def test_summarise_reports_fold3_as_official_signer():
    rows = [{"model": "m", "split": "signer_independent_fold3", "seed": s,
             "cer_greedy": 0.3, "cer_beam": 0.29} for s in (0, 1, 2)]
    out = summarise(pd.DataFrame(rows)).set_index(["split", "decoding"])
    assert out.loc[("official_signer (= fold 3)", "beam"), "cer_mean"] == pytest.approx(0.29)


def test_folds_use_official_signer_ids_and_fold3_is_official_signer():
    import json
    labels = pd.read_csv("data/splits/signer_labels.csv")
    assert set(labels["signer"]) == {"signer_00", "signer_01", "signer_02"}
    f3 = json.load(open("data/splits/signer_independent_fold3.json"))
    off = json.load(open("data/splits/official_signer.json"))
    for part in ("train", "val", "test"):
        assert set(f3[part]) == set(off[part])


@pytest.mark.data
@OFFICIAL
def test_frame_loss_off_by_default_and_runs_when_on():
    """lambda = 0: baseline unchanged (no frame head, same size). lambda > 0: one training
    pass works and gives a positive frame loss."""
    from src.data.dataset import ISLFSDataset, make_loader
    from src.train import setup_frame_loss, train_one_epoch
    cfg = setup_run(load_config("configs/baseline_mlp.yaml"), "standard", 0)
    assert setup_frame_loss(cfg) == 0.0 and not cfg["data"]["letter_labels"]
    base = build_model(cfg["model"], 218, NUM_CLASSES)
    assert base.frame_out is None
    assert sum(p.numel() for p in base.parameters()) == 1_712_668      # as in the earlier runs

    cfg["train"]["frame_loss_weight"] = 0.5
    assert setup_frame_loss(cfg) == 0.5 and cfg["data"]["letter_labels"] and cfg["model"]["frame_head"]
    torch.manual_seed(0)
    ds = ISLFSDataset(cfg, "train", augment=True, uids=ISLFSDataset(cfg, "train").uids[:4])
    model = build_model(cfg["model"], ds.feature_dim, NUM_CLASSES)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    total, l_ctc, l_frame = train_one_epoch(model, make_loader(ds, 2), opt, ctc, "cpu", 1.0, 0.5)
    assert l_frame > 0 and total == pytest.approx(l_ctc + 0.5 * l_frame, rel=1e-4)
