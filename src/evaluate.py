"""Evaluation: run a model over a data loader, decode (greedy and/or beam), compute CER.

Used by src/train.py (validation every epoch, test at the end). Can also be run on its own
to re-test a saved checkpoint:

    python -m src.evaluate --run results/runs/baseline_mlp/standard/seed0
(reads config.yaml from that folder and best.pt from the matching checkpoint folder,
prints greedy + beam CER on the test set; nothing is overwritten)
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from src.data.text import decode
from src.utils.metrics import beam_search_decode, cer, greedy_decode


@torch.no_grad()
def predict(model, loader, device: str = "cpu", beam_width: int = 0) -> dict:
    """Decode every sample in `loader`.

    Returns {"uid": [...], "reference": [...], "greedy": [...], "beam": [...]}
    ("beam" only if beam_width > 0)."""
    was_training = model.training
    model.eval()
    out = {"uid": [], "reference": [], "greedy": []}
    if beam_width:
        out["beam"] = []
    for batch in loader:
        lp = model(batch["x"].to(device), batch["x_lens"].to(device)).cpu().numpy()
        for i, n in enumerate(batch["x_lens"].tolist()):
            frames = lp[i, :n]
            out["uid"].append(batch["uid"][i])
            out["reference"].append(batch["text"][i])
            out["greedy"].append(decode(greedy_decode(frames)))
            if beam_width:
                out["beam"].append(decode(beam_search_decode(frames, beam_width=beam_width)))
    model.train(was_training)
    return out


def scores(pred: dict) -> dict:
    """CER (and letter accuracy = 1 - CER) for each decoding in `pred`."""
    res = {}
    for kind in ("greedy", "beam"):
        if kind in pred:
            c = cer(pred["reference"], pred[kind])
            res[f"cer_{kind}"] = c
            res[f"letter_acc_{kind}"] = 1.0 - c
    return res


def main(run_dir: str) -> None:
    """Re-test the best checkpoint of a finished run (prints the scores)."""
    from src.data.dataset import make_loader
    from src.data.text import NUM_CLASSES
    from src.models import build_model
    from src.train import make_datasets

    run = Path(run_dir)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    ckpt = Path(cfg["run"]["ckpt_dir"]) / "best.pt"
    _, _, test = make_datasets(cfg)
    model = build_model(cfg["model"], test.feature_dim, NUM_CLASSES, cfg["preprocess"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    bs = cfg["train"].get("eval_batch_size", cfg["train"]["batch_size"])
    pred = predict(model, make_loader(test, bs),
                   beam_width=cfg["train"]["beam_width"])
    print(json.dumps(scores(pred), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="results folder of a finished run")
    main(p.parse_args().run)
