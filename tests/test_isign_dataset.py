"""iSign as a second training source (src/data/isign.py, dataset/train changes, 2026-12-17).
Fast: tiny made-up tables only, no real data needed."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.data import isign
from src.train import frame_loss, weighted_ctc
from src.utils.config import load_config


def _tables(tmp_path):
    """3 clips: c1 + c2 kept, c3 excluded by the manifest (its video is in val/test)."""
    pd.DataFrame({"clip_uid": ["c1", "c2", "c3"], "source_video": ["vidA", "vidB", "vidC"],
                  "exclude": [False, False, True]}).to_csv(tmp_path / "m.csv", index=False)
    pd.DataFrame({"uid": ["c1", "c2", "c3", "c2"],
                  "matched_word": ["Swami Sivananda (initials:ss)", "Kohli", "delhi", "Article 370"],
                  "start_sec": [1.0, 2.0, 0.0, 5.0], "end_sec": [2.0, 3.0, 1.0, 6.0]}
                 ).to_csv(tmp_path / "det.csv", index=False)
    pd.DataFrame({"uid": ["c2", "c1"], "word": ["kohli", "rabin"],
                  "start_sec": [2.2, 4.0], "end_sec": [3.1, 5.0]}).to_csv(tmp_path / "sw.csv", index=False)
    return {"data": {"isign_manifest": str(tmp_path / "m.csv"),
                     "isign_detection_csv": str(tmp_path / "det.csv"),
                     "isign_sliding_csv": str(tmp_path / "sw.csv")}}


def test_detection_label_uses_initials():
    assert isign.detection_label("Swami Sivananda (initials:ss)") == "ss"
    assert isign.detection_label("sylhet") == "sylhet"


def test_load_segments_cleaning_exclusion_and_duplicates(tmp_path):
    segs, counts = isign.load_segments(_tables(tmp_path))
    texts = dict(zip(segs["uid"], segs["text"]))
    assert sorted(texts.values()) == ["kohli", "rabin", "ss"]      # same clean_text as ISL-FS
    assert counts["after_manifest_exclude"] == 5                    # c3 (excluded) is gone
    assert counts["dropped_digits"] == 1                            # 'Article 370', like ISL-FS
    assert counts["dropped_duplicate_det_sw"] == 1                  # kohli found twice -> det kept
    assert all(u.startswith("isign:") for u in texts)
    assert set(segs["source_video"]) == {"vidA", "vidB"}


def test_cut_segment_keeps_frames_inside_the_times():
    n = 10
    d = {"kp": np.zeros((n, 54, 3), np.float32), "mask": np.ones((n, 54), np.uint8),
         "pose_vis": np.ones((n, 12), np.float32), "fps": 10.0, "width": 300, "height": 300,
         "frame_idx": np.arange(20, 20 + n)}                         # times 2.0 .. 2.9 s
    seg = isign.cut_segment(d, 2.2, 2.5)
    assert len(seg["kp"]) == 4 and len(seg["mask"]) == 4 and seg["width"] == 300


def test_leak_check_both_sources():
    split = {"name": "standard", "train": ["vidA_seg000"], "val": ["vidB_seg001"], "test": ["vidC_seg002"]}
    ok = pd.DataFrame({"uid": ["isign:c1:det0"], "source_video": ["vidX"]})
    isign.check_no_leak_isign(split, ok)
    bad = pd.DataFrame({"uid": ["isign:c9:det0"], "source_video": ["vidC"]})   # a TEST video
    with pytest.raises(AssertionError, match="val/test source videos"):
        isign.check_no_leak_isign(split, bad)
    with pytest.raises(AssertionError, match="signer"):
        isign.check_no_leak_isign(dict(split, test_signer="signer_00"), ok)


def test_signer_folds_are_blocked_with_a_clear_message():
    isign.require_split_allowed("standard")
    for name in ("signer_independent_fold1", "official_signer"):
        with pytest.raises(ValueError, match="signer labels"):
            isign.require_split_allowed(name)


def test_weighted_ctc_matches_plain_ctc_and_scales():
    torch.manual_seed(0)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="mean")
    lp = torch.randn(3, 12, 28).log_softmax(-1)
    batch = {"y": torch.tensor([[2, 3, 4], [5, 6, 0], [7, 0, 0]]), "y_lens": torch.tensor([3, 2, 1])}
    x_lens = torch.tensor([12, 10, 8])
    plain = ctc(lp.transpose(0, 1), batch["y"], x_lens, batch["y_lens"])
    ones = weighted_ctc(ctc, lp, dict(batch, weight=torch.ones(3)), x_lens, "cpu")
    other = weighted_ctc(ctc, lp, dict(batch, weight=torch.tensor([1.0, 1.0, 0.999999])), x_lens, "cpu")
    half = weighted_ctc(ctc, lp, dict(batch, weight=torch.full((3,), 0.5)), x_lens, "cpu")
    assert torch.allclose(ones, plain) and torch.allclose(other, plain, atol=1e-4)
    assert torch.allclose(half, plain * 0.5, atol=1e-5)


def test_frame_loss_is_zero_not_nan_without_labels():
    logits = torch.randn(2, 5, 28, requires_grad=True)
    assert frame_loss(logits, torch.full((2, 5), -100)).item() == 0.0
    assert torch.isfinite(frame_loss(logits, torch.tensor([[2] * 5, [-100] * 5])))


def test_configs():
    base = load_config("configs/base.yaml")["data"]
    assert base["use_isign"] is False and base["isign_weight"] == 0.5
    both = load_config("configs/train_both.yaml")
    assert both["data"]["use_isign"] is True and both["data"]["isign_weight"] == 0.5
    assert both["train"]["frame_loss_weight"] == 0.3
    assert both["out"]["results_dir"] == "results/runs/train_both"


def test_quality_filter_drops_segments_with_hands_missing(tmp_path):
    """B2 filter: a segment is dropped if a hand is missing in more than max_pct % of its frames."""
    n = 10
    mask = np.ones((n, 54), np.uint8)
    mask[5:, 21:42] = 0                                  # right hand missing in frames 5..9
    np.savez(tmp_path / "c1.npz", mask=mask, fps=10.0, frame_idx=np.arange(n))
    segs = pd.DataFrame({"uid": ["a", "b"], "clip_uid": ["c1", "c1"],
                         "start_sec": [0.0, 0.5], "end_sec": [0.45, 0.95]})
    assert isign.hand_missing_pct(mask[5:], "any") == 100.0
    assert isign.hand_missing_pct(mask[5:], "both") == 0.0
    kept, dropped = isign.quality_filter(segs, tmp_path, 40, "any")
    assert list(kept["uid"]) == ["a"] and dropped == 1
    kept, dropped = isign.quality_filter(segs, tmp_path, 40, "both")    # one hand is enough
    assert list(kept["uid"]) == ["a", "b"] and dropped == 0


def test_finetune_config():
    ft = load_config("configs/finetune_isign.yaml")
    assert ft["train"]["init_checkpoint"] == "models/demo_model.pt"
    assert ft["data"]["use_isign"] and ft["data"]["isign_max_missing_pct"] == 40
    assert ft["train"]["frame_loss_weight"] == 0.3 and ft["train"]["lr"] < 0.001
    assert ft["model"]["name"] == "mlp_bilstm"
