"""Signer-independent evaluation set-up: leak guards of the per-fold LM, frame-loss configs."""
import pandas as pd
import pytest

from src.utils.config import load_config
from tools.build_char_lm import split_texts
from tools.eval_signer_folds import FOLDS, check_lm_split, stop_reason


def test_split_texts_uses_only_the_given_parts():
    ann = pd.Series({"a": "Delhi", "b": "Goa ", "c": "pune"})
    t = split_texts({"train": ["a"], "val": ["b"], "test": ["c"]}, ann)
    assert t == {"train": ["delhi"], "val": ["goa"], "test": ["pune"]}
    with pytest.raises(AssertionError):           # a test clip inside train must stop the build
        split_texts({"train": ["a", "c"], "val": ["b"], "test": ["c"]}, ann)


def test_fold_evaluation_refuses_an_lm_of_another_split():
    check_lm_split({"split": FOLDS[0]}, FOLDS[0])
    check_lm_split({}, "standard")                # older standard LMs carry no split field
    with pytest.raises(AssertionError):
        check_lm_split({}, FOLDS[0])              # the standard LM holds the fold's test signer
    with pytest.raises(AssertionError):
        check_lm_split({"split": FOLDS[1]}, FOLDS[0])


def test_frameloss_configs_differ_from_the_base_only_in_the_loss():
    base = load_config("configs/baseline_mlp_laptop.yaml")
    for name in ("configs/baseline_mlp_frameloss.yaml", "configs/baseline_mlp_frameloss_laptop.yaml"):
        fl = load_config(name)
        assert fl["train"]["frame_loss_weight"] == 0.3
        assert fl["model"] == base["model"] and fl["preprocess"] == base["preprocess"]
        assert {k: v for k, v in fl["train"].items() if k != "frame_loss_weight"} == \
               {k: v for k, v in base["train"].items() if k != "frame_loss_weight"}
        assert fl["out"]["results_dir"] != base["out"]["results_dir"]


def test_stop_reason():
    cfg = {"max_epochs": 150, "min_epochs": 30, "patience": 20}
    assert stop_reason({"epochs_run": 104, "best_epoch": 84}, cfg) == "early stopping"   # the epoch-84 run
    assert stop_reason({"epochs_run": 76, "best_epoch": 70}, cfg) == "time budget"
    assert stop_reason({"epochs_run": 150, "best_epoch": 149}, cfg) == "max epochs"
