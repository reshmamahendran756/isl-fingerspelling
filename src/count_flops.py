"""Count the arithmetic (FLOPs) of one training epoch, to estimate GPU time without a GPU.

    python -m src.count_flops --configs configs/baseline_mlp.yaml configs/twohand_conformer.yaml

A FLOP is one multiplication or addition. PyTorch's FlopCounterMode counts them while the
model really runs: forward + backward over every training batch of the standard split
(no augmentation, so the count is repeatable) plus the forward pass over the validation
set. The optimizer step is left out (tiny compared with the rest).

GPU time ESTIMATE = FLOPs / (fraction of the GPU's peak speed actually reached x peak).
The Kaggle T4's peak is 8.1 TFLOP/s in float32 (NVIDIA spec). Small models with
short sequences reach only a fraction of the peak, so the estimate is given for 10 % and
30 %. It is an estimate, not a measurement: the real number comes from the timing cell in
notebooks/train_kaggle.ipynb. For LSTMs the estimate is too optimistic (an LSTM must
process the frames one after the other, which a GPU cannot fully parallelise).
Output: results/speed/flops.json and flops.md.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from src.data.dataset import make_loader
from src.data.text import BLANK, NUM_CLASSES
from src.models import build_model
from src.train import leak_check, make_datasets, setup_frame_loss, setup_run
from src.utils.config import load_config
from src.utils.run_log import git_info
from src.utils.seed import set_seed

T4_PEAK_FP32 = 8.1e12          # FLOP/s, NVIDIA T4 datasheet
UTILISATION = (0.10, 0.30)     # assumed fraction of the peak that is reached


def count(config: str) -> dict:
    cfg = setup_run(load_config(config), "standard", 0)
    setup_frame_loss(cfg)
    leak_check(cfg)
    set_seed(0)
    train_ds, val_ds, _ = make_datasets(cfg)
    train_ds.augment = False                       # repeatable count
    model = build_model(cfg["model"], train_ds.feature_dim, NUM_CLASSES, cfg["preprocess"])
    ctc = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)
    bs = cfg["train"]["batch_size"]
    with FlopCounterMode(display=False) as fc_train:
        model.train()
        for batch in make_loader(train_ds, bs, shuffle=True, seed=1):
            lp = model(batch["x"], batch["x_lens"])
            loss = ctc(lp.transpose(0, 1), batch["y"], batch["x_lens"], batch["y_lens"])
            loss.backward()
            model.zero_grad()
    with FlopCounterMode(display=False) as fc_val, torch.no_grad():
        model.eval()
        for batch in make_loader(val_ds, cfg["train"].get("eval_batch_size", bs)):
            model(batch["x"], batch["x_lens"])
    total = fc_train.get_total_flops() + fc_val.get_total_flops()
    return {"config": config, "model": cfg["model"]["name"],
            "params": sum(p.numel() for p in model.parameters()),
            "train_flops": fc_train.get_total_flops(), "val_flops": fc_val.get_total_flops(),
            "epoch_tflop": round(total / 1e12, 3),
            "t4_seconds_at_30pct": round(total / (UTILISATION[1] * T4_PEAK_FP32), 2),
            "t4_seconds_at_10pct": round(total / (UTILISATION[0] * T4_PEAK_FP32), 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", required=True)
    a = p.parse_args()
    rows = [count(c) for c in a.configs]
    out = Path("results/speed")
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"git": git_info(), "t4_peak_fp32": T4_PEAK_FP32, "utilisation": UTILISATION,
               "rows": rows}, open(out / "flops.json", "w"), indent=1)
    lines = ["# FLOPs per training epoch (standard split) and a T4 GPU time ESTIMATE", "",
             f"Written by `python -m src.count_flops --configs {' '.join(a.configs)}`. "
             "Compute only (forward + backward on train, forward on validation); data loading "
             "and Python overhead are not included. See the docstring of src/count_flops.py.", "",
             "| model | parameters | TFLOP per epoch | T4 compute time at 30 % of peak | at 10 % of peak |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['params']:,} | {r['epoch_tflop']} | "
                     f"{r['t4_seconds_at_30pct']} s | {r['t4_seconds_at_10pct']} s |")
    (out / "flops.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
