"""Keep a copy of the best FINE-TUNED epoch while a fine-tuning run trains.

src/train.py keeps best.pt = the best epoch INCLUDING epoch 0 (the starting model). If the
fine-tune never beats its start, best.pt stays the starting model, and an "ISL-FS + iSign"
model built from it would really be the old model. This watcher keeps, next to it,
best_finetuned.pt = the epoch >= 1 with the lowest ISL-FS VALIDATION greedy CER (the same
criterion as best.pt), copied from last.pt right after that epoch (train.py writes log.csv
after last.pt, and the next epoch takes minutes, so last.pt is that epoch's weights).

    nohup python -m tools.snapshot_best_finetuned > logs/snapshot_best_finetuned.log 2>&1 &
Stops when no training process is left.
"""
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch

RUN = Path("results/runs/finetune_isign/standard/seed0")
CKPT = Path("checkpoints/finetune_isign/standard/seed0")


def best_saved() -> float:
    f = CKPT / "best_finetuned.pt"
    return torch.load(f, map_location="cpu", weights_only=False)["val_cer"] if f.exists() else float("inf")


def main() -> None:
    seen = 0
    while True:
        if (RUN / "log.csv").exists():
            log = pd.read_csv(RUN / "log.csv")
            log = log[log["epoch"] >= 1]
            if len(log) and int(log["epoch"].max()) > seen:
                seen = int(log["epoch"].max())
                row = log[log["epoch"] == seen].iloc[0]
                if row["val_cer_greedy"] < best_saved():
                    ck = torch.load(CKPT / "last.pt", map_location="cpu", weights_only=False)
                    if ck["state"]["epoch"] == seen:            # last.pt really is that epoch
                        torch.save({"model": ck["model"], "epoch": seen, "val_cer": float(row["val_cer_greedy"])},
                                   CKPT / "best_finetuned.pt")
                        print(time.strftime("%H:%M:%S"), f"best_finetuned.pt <- epoch {seen} "
                              f"(val CER {row['val_cer_greedy']:.4f})", flush=True)
        alive = subprocess.run(["pgrep", "-f", "src.train --config configs/finetune_isign.yaml"],
                               capture_output=True).returncode == 0
        if not alive:
            print(time.strftime("%H:%M:%S"), "training finished; watcher stops", flush=True)
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
