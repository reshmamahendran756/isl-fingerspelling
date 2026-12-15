"""Overfit test: a model must memorise 10 training clips (CER close to 0).

By default the model is a tiny BiGRU + CTC (configs/overfit.yaml). With
`overfit.model: config` the model from the config's `model:` part is used instead
(configs/overfit_twohand.yaml = our Phase 5 Conformer), and `train.frame_loss_weight` > 0
also trains the frame-level letter loss.

Why: a model that cannot even memorise 10 examples it sees over and over again points
to a bug in the pipeline (labels, padding, lengths, loss or decoding), not to a weak
model. No augmentation here, on purpose.

Usage (from the repo root):
    python -m src.overfit_test                         # uses configs/overfit.yaml
    python -m src.overfit_test --config configs/overfit_twohand.yaml
Outputs in overfit.out_dir (e.g. results/overfit/): log.csv, curve.png, predictions.csv,
run_info.json
"""
import argparse
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data.dataset import ISLFSDataset, collate
from src.data.text import BLANK, NUM_CLASSES, decode
from src.models import build_model
from src.models.bigru_ctc import BiGRUCTC
from src.train import setup_frame_loss
from src.utils.config import load_config
from src.utils.metrics import beam_search_decode, cer, greedy_decode
from src.utils.run_log import save_run_info
from src.utils.seed import set_seed


def predict(model, batch, beam: bool = False) -> list[str]:
    """Decode the model output for a batch into texts."""
    model.eval()
    with torch.no_grad():
        lp = model(batch["x"], batch["x_lens"])
    texts = []
    for i, n in enumerate(batch["x_lens"].tolist()):
        frames = lp[i, :n].numpy()
        ids = beam_search_decode(frames, beam_width=10) if beam else greedy_decode(frames)
        texts.append(decode(ids))
    model.train()
    return texts


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    oc = cfg["overfit"]
    frame_w = setup_frame_loss(cfg) if "train" in cfg else 0.0     # switches on letter labels
    set_seed(cfg["seed"])
    out = Path(oc["out_dir"]); out.mkdir(parents=True, exist_ok=True)

    full = ISLFSDataset(cfg, "train")
    uids = random.Random(cfg["seed"]).sample(full.uids, oc["n_samples"])
    ds = ISLFSDataset(cfg, "train", uids=uids)
    batch = collate([ds[i] for i in range(len(ds))])        # all 10 clips in one batch
    print(f"{len(ds)} clips, feature dim {ds.feature_dim}, frames {batch['x_lens'].tolist()}")
    print("texts:", batch["text"])

    if oc.get("model") == "config":
        model = build_model(cfg["model"], ds.feature_dim, NUM_CLASSES, cfg["preprocess"])
    else:
        model = BiGRUCTC(ds.feature_dim, NUM_CLASSES, oc["hidden"], oc["layers"])
    print(f"model {cfg['model']['name'] if oc.get('model') == 'config' else 'bigru_ctc'}, "
          f"frame loss weight {frame_w}")
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=oc["lr"])
    ctc = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)

    log, t0, reached = [], time.time(), None
    for step in range(1, oc["max_steps"] + 1):
        if frame_w > 0:
            lp, frame_logits = model(batch["x"], batch["x_lens"], return_frame=True)
        else:
            lp = model(batch["x"], batch["x_lens"])              # (B, T, C)
        # CTCLoss wants (T, B, C)
        loss = ctc(lp.transpose(0, 1), batch["y"], batch["x_lens"], batch["y_lens"])
        if frame_w > 0:
            loss = loss + frame_w * torch.nn.functional.cross_entropy(
                frame_logits.reshape(-1, NUM_CLASSES), batch["frame_y"].reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % oc["eval_every"] == 0 or step == 1:
            c = cer(batch["text"], predict(model, batch))
            log.append({"step": step, "loss": loss.item(), "cer_greedy": c,
                        "seconds": round(time.time() - t0, 1)})
            print(f"step {step:5d}  loss {loss.item():.4f}  greedy CER {c:.4f}")
            if c == 0.0 and reached is None:
                reached = step
            if reached is not None and step >= reached + 4 * oc["eval_every"]:
                break                                         # stayed at 0 for a while: done

    greedy, beam = predict(model, batch), predict(model, batch, beam=True)
    metrics = {"n_samples": len(ds), "n_params": n_params, "frame_loss_weight": frame_w, "steps": step,
               "first_step_cer_0": reached, "final_loss": round(loss.item(), 5),
               "cer_greedy": cer(batch["text"], greedy), "cer_beam": cer(batch["text"], beam),
               "seconds": round(time.time() - t0, 1)}
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    pd.DataFrame({"uid": batch["uid"], "reference": batch["text"], "greedy": greedy,
                  "beam": beam}).to_csv(out / "predictions.csv", index=False)
    df = pd.DataFrame(log)
    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(df["step"], df["loss"], color="tab:blue"); ax1.set_yscale("log")
    ax1.set_xlabel("step"); ax1.set_ylabel("CTC loss (log scale)", color="tab:blue")
    ax2 = ax1.twinx(); ax2.plot(df["step"], df["cer_greedy"], color="tab:red")
    ax2.set_ylabel("greedy CER", color="tab:red")
    fig.suptitle(f"Overfit test: {len(ds)} clips ({oc['out_dir']})"); fig.tight_layout()
    fig.savefig(out / "curve.png", dpi=150); plt.close(fig)
    save_run_info(out, cfg, metrics)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/overfit.yaml")
    main(parser.parse_args().config)
