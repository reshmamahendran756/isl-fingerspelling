"""Test ANY saved checkpoint on the test set of a split (greedy + beam CER), without training.

Used overnight to compare the demo model at epoch 32 with the final (early-stopped) model.

    python -m tools.eval_checkpoint --ckpt models/epoch32_best.pt --config models/epoch32_config.yaml \
        --split standard --out results/demo_model_eval/epoch32.json
"""
import argparse
import json
import time
from pathlib import Path

import torch

from src.data.dataset import make_loader
from src.data.text import NUM_CLASSES
from src.evaluate import predict, scores
from src.models import build_model
from src.train import leak_check, make_datasets, setup_run
from src.utils.config import load_config
from src.utils.run_log import git_info


def main(args):
    torch.set_num_threads(args.threads)
    cfg = setup_run(load_config(args.config), args.split, 0)
    leak_check(cfg)
    _, _, test = make_datasets(cfg)
    model = build_model(cfg["model"], test.feature_dim, NUM_CLASSES, cfg["preprocess"])
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    t0 = time.time()
    pred = predict(model, make_loader(test, 32), beam_width=cfg["train"]["beam_width"])
    res = {"checkpoint": args.ckpt, "epoch": ck.get("epoch"), "val_cer_greedy": ck.get("val_cer"),
           "split": args.split, "n_test": len(test), **scores(pred),
           "seconds": round(time.time() - t0, 1), "git": git_info()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    import pandas as pd
    pd.DataFrame(pred).to_csv(out.with_suffix(".predictions.csv"), index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--split", default="standard")
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=2)
    main(p.parse_args())
