"""Profile ONE training epoch: where does the time go?

    python -m src.profile_epoch --config configs/baseline_mlp.yaml --threads 4 8

For each thread count it runs one epoch from a fresh model (seed 0, standard split) and
measures separately:
  data       time spent waiting for the next batch (loading + augmentation + padding)
  train      forward + CTC loss + backward + optimizer step
  val_model  running the model over the validation set
  val_greedy greedy decoding of the validation set (what training uses every epoch)
  val_beam   beam-search decoding of the same outputs (only for comparison: training
             does NOT do this every epoch; beam search is used for the final test only)
Results: results/speed/profile_<model>.json and .md. Nothing else is saved.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from src.data.dataset import make_loader
from src.data.text import BLANK, NUM_CLASSES
from src.models import build_model
from src.train import get_device, leak_check, make_datasets, setup_run
from src.utils.config import load_config
from src.utils.cpu import physical_cores
from src.utils.metrics import beam_search_decode, greedy_decode
from src.utils.run_log import git_info
from src.utils.seed import set_seed


def profile(cfg: dict, threads: int, device: str) -> dict:
    torch.set_num_threads(threads)
    set_seed(0)
    tc = cfg["train"]
    train_ds, val_ds, _ = make_datasets(cfg)
    model = build_model(cfg["model"], train_ds.feature_dim, NUM_CLASSES, cfg["preprocess"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    ctc = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)
    t = {"data": 0.0, "train": 0.0, "val_model": 0.0, "val_greedy": 0.0, "val_beam": 0.0}

    # ---- training epoch
    model.train()
    loader = make_loader(train_ds, tc["batch_size"], shuffle=True,
                         num_workers=tc["num_workers"], seed=1)
    it = iter(loader)
    t_epoch = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            break
        t1 = time.perf_counter()
        x, x_lens = batch["x"].to(device), batch["x_lens"].to(device)
        lp = model(x, x_lens)
        loss = ctc(lp.transpose(0, 1), batch["y"].to(device), x_lens, batch["y_lens"].to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        t["data"] += t1 - t0
        t["train"] += time.perf_counter() - t1

    # ---- validation (same as src.evaluate.predict, but timed in parts)
    model.eval()
    eval_bs = tc.get("eval_batch_size", tc["batch_size"])
    with torch.no_grad():
        for batch in make_loader(val_ds, eval_bs):
            t0 = time.perf_counter()
            lp = model(batch["x"].to(device), batch["x_lens"].to(device)).cpu().numpy()
            t1 = time.perf_counter()
            for i, n in enumerate(batch["x_lens"].tolist()):
                greedy_decode(lp[i, :n])
            t2 = time.perf_counter()
            for i, n in enumerate(batch["x_lens"].tolist()):
                beam_search_decode(lp[i, :n], beam_width=tc["beam_width"])
            t3 = time.perf_counter()
            t["val_model"] += t1 - t0
            t["val_greedy"] += t2 - t1
            t["val_beam"] += t3 - t2
    total = time.perf_counter() - t_epoch
    # what one epoch of src/train.py costs: everything except the comparison-only beam search
    epoch = total - t["val_beam"]
    return {"threads": threads, "device": device, "n_train": len(train_ds), "n_val": len(val_ds),
            **{f"seconds_{k}": round(v, 2) for k, v in t.items()},
            "seconds_epoch_as_trained": round(epoch, 1),
            "seconds_epoch_if_beam_every_epoch": round(total, 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--split", default="standard")
    p.add_argument("--threads", nargs="+", type=int, default=[physical_cores()])
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    cfg = setup_run(load_config(a.config), a.split, 0)
    leak_check(cfg)
    device = get_device(a.device)
    rows = []
    for n in a.threads:
        r = profile(cfg, n, device)
        print(json.dumps(r), flush=True)
        rows.append(r)
    out = Path("results/speed")
    out.mkdir(parents=True, exist_ok=True)
    name = cfg["model"]["name"]
    info = {"config": a.config, "split": a.split, "physical_cores": physical_cores(),
            "git": git_info(), "runs": rows}
    json.dump(info, open(out / f"profile_{name}.json", "w"), indent=1)
    lines = [f"# One-epoch profile: {name} ({a.split} split, {device})", "",
             f"Written by `python -m src.profile_epoch --config {a.config} --threads "
             f"{' '.join(map(str, a.threads))}`. Physical cores: {physical_cores()}.", "",
             "| threads | data loading | training (fwd+bwd+step) | val: model | val: greedy decode "
             "| epoch as trained | val: beam decode (not done per epoch) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['threads']} | {r['seconds_data']} s | {r['seconds_train']} s | "
                     f"{r['seconds_val_model']} s | {r['seconds_val_greedy']} s | "
                     f"**{r['seconds_epoch_as_trained']} s** | {r['seconds_val_beam']} s |")
    (out / f"profile_{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
