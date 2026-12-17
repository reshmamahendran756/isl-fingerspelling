"""Train one model on one split with one seed, then test it.

Usage (from the repo root):
    python -m src.train --config configs/baseline_mlp.yaml --split standard --seed 0
    python -m src.train ... --resume           # continue from last.pt after a crash / timeout
    python -m src.train ... --time-epochs 2    # only time 2 epochs (no files kept), for estimates

Splits: standard, official_signer, signer_independent_fold1, signer_independent_fold2,
signer_independent_fold3 (the json files in data/splits/).

What happens:
  1. Leak check: train, val and test must share no segment, no source video, and (for
     signer folds) no signer. The script stops with an error otherwise.
  2. Every epoch: train on the train set (with augmentation), compute greedy CER on the
     validation set, save checkpoints/<...>/last.pt (everything needed to resume) and,
     if the validation CER is the best so far, best.pt.
  3. Early stopping: stop when the validation CER has not improved for `patience` epochs
     (never before `min_epochs`).
  Optional frame-level letter loss (train.frame_loss_weight = lambda, default 0 = off):
     loss = CTC + lambda * cross-entropy(frame head, official letter of each frame).
     CTC only knows the word; the extra loss tells the model which letter each frame
     shows (ISL-FS-Dense's "frame + word" training). Frames without a letter are skipped.
  4. Test: load best.pt, decode the test set with greedy AND beam search, save
     metrics.json, predictions.csv, log.csv, config.yaml, run_info.json in
     results/runs/<model>/<split>/seed<k>/.

  Fine-tuning (train.init_checkpoint: a .pt file): start from those weights instead of a
     random model (a new frame head, if any, starts random). The starting model's validation
     CER is "epoch 0": if no epoch beats it, best.pt stays the starting model.
  Time budget (--deadline): training stops between epochs once the deadline is passed OR
     the next epoch would not finish before it (estimated from the last epoch).
     --finish-at-deadline then tests best.pt as if training had ended normally.

  Optional second source, iSign (data.use_isign, default false; src/data/isign.py): extra
     weakly labelled segments in the TRAIN set only. Each sample's CTC loss is multiplied by
     its weight (1 for ISL-FS, data.isign_weight for iSign) before averaging over the batch.
     The frame loss only sees ISL-FS frames (iSign has no letter annotations).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import isign
from src.data.dataset import ISLFSDataset, isign_segments_with_keypoints, make_loader
from src.data.make_splits import check_no_leak
from src.data.text import BLANK, NUM_CLASSES
from src.evaluate import predict, scores
from src.models import build_model
from src.utils.config import load_config
from src.utils.cpu import physical_cores
from src.utils.run_log import git_info, save_run_info
from src.utils.seed import set_seed

SPLITS = ["standard", "official_signer", "signer_independent_fold1",
          "signer_independent_fold2", "signer_independent_fold3"]
# What src.run_experiments runs by default. official_signer is left out because it holds
# exactly the same segments as fold 3 (asserted in make_splits); aggregate_results
# reports fold 3 under both names.
RUN_SPLITS = ["standard", "signer_independent_fold1", "signer_independent_fold2",
              "signer_independent_fold3"]


def setup_run(cfg: dict, split: str, seed: int) -> dict:
    """Fill in the split file, seed and output folders for this run."""
    cfg = json.loads(json.dumps(cfg))                      # deep copy
    cfg["seed"] = seed
    cfg["data"]["split_file"] = f"data/splits/{split}.json"
    cfg["run"] = {"split": split,
                  "results_dir": f"{cfg['out']['results_dir']}/{split}/seed{seed}",
                  "ckpt_dir": f"{cfg['out']['ckpt_dir']}/{split}/seed{seed}"}
    return cfg


def leak_check(cfg: dict) -> None:
    """Stop if test segments, source videos or signers appear in train/val, or if the
    data comes from our real-world set (TEST ONLY, never used here)."""
    for key in ("keypoint_dir", "split_file", "annotations"):
        assert "realworld" not in cfg["data"][key], f"data/realworld is test only ({key})"
    split = json.load(open(cfg["data"]["split_file"]))
    # official signer ids (data/splits/signer_labels.csv: uid, video_id, signer)
    labels = pd.read_csv(cfg["data"]["signer_labels"])
    signers = dict(zip(labels["uid"], labels["signer"])) if "test_signer" in split else None
    check_no_leak(split, labels, signers)
    if cfg["data"].get("use_isign", False):
        # the second source: allowed split, no val/test source video, no uid clash
        isign.require_split_allowed(split.get("name", Path(cfg["data"]["split_file"]).stem))
        videos = dict(zip(labels["uid"], labels["video_id"]))
        isign.check_no_leak_isign(split, isign_segments_with_keypoints(cfg), videos)


def make_datasets(cfg: dict):
    """(train, val, test) datasets. `data.format` chooses the input pipeline:
    "ours" (src/data/dataset.py, our preprocessing + features) or "handreader"
    (src/baselines/handreader_kp.py, HandReader's own preprocessing and augmentation)."""
    fmt = cfg["data"].get("format", "ours")
    if cfg["data"].get("use_isign", False) and fmt != "ours":
        raise ValueError("data.use_isign works only with data.format 'ours'")
    if fmt == "ours":
        cls = ISLFSDataset
    elif fmt == "handreader":
        from src.baselines.handreader_kp import HandReaderKPDataset as cls
    else:
        raise ValueError(f"unknown data.format '{fmt}'")
    return cls(cfg, "train", augment=True), cls(cfg, "val"), cls(cfg, "test")


def make_scheduler(opt, tc: dict):
    """plateau (default): halve the learning rate when the validation CER stops improving.
    multistep: multiply it by `lr_factor` at fixed epochs (`lr_milestones`), as HandReader."""
    if tc.get("scheduler", "plateau") == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=tc["lr_factor"],
                                                          patience=tc["lr_patience"])
    return torch.optim.lr_scheduler.MultiStepLR(opt, milestones=tc["lr_milestones"], gamma=tc["lr_factor"])


def get_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def rng_state() -> dict:
    """All random generator states (saved in last.pt so a resumed run continues the same)."""
    st = {"python": random.getstate(), "numpy": np.random.get_state(),
          "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def setup_frame_loss(cfg: dict) -> float:
    """Read train.frame_loss_weight (lambda). If > 0, switch on what it needs: the frame
    labels in the dataset (data.letter_labels) and the model's frame head."""
    lam = float(cfg["train"].get("frame_loss_weight", 0.0))
    if lam > 0:
        assert cfg["data"].get("format", "ours") == "ours", "frame loss: only for our own models"
        cfg["data"]["letter_labels"] = True
        cfg["model"]["frame_head"] = True
    return lam


def weighted_ctc(ctc, lp, batch, x_lens, device):
    """CTC loss with one weight per sample (batch["weight"]: 1 for ISL-FS, isign_weight for
    iSign). With all weights 1 this equals the plain `ctc(...)` (same reduction)."""
    y, y_lens = batch["y"].to(device), batch["y_lens"].to(device)
    w = batch.get("weight")
    if w is None or bool((w == 1).all()):
        return ctc(lp.transpose(0, 1), y, x_lens, y_lens)           # CTCLoss wants (T, B, C)
    per = torch.nn.functional.ctc_loss(lp.transpose(0, 1), y, x_lens, y_lens, blank=ctc.blank,
                                       reduction="none", zero_infinity=ctc.zero_infinity)
    w = w.to(per.device)
    if ctc.reduction == "mean":       # PyTorch's "mean": divide by label length, then batch mean
        return (w * per / y_lens.clamp(min=1)).mean()
    if ctc.reduction == "sum":
        return (w * per).sum()
    raise ValueError(f"unsupported ctc reduction {ctc.reduction}")


def frame_loss(frame_logits, frame_y):
    """Cross-entropy over frames that have a letter; 0 if the batch has none (e.g. only
    iSign samples), instead of NaN."""
    frame_y = frame_y.reshape(-1)
    if not bool((frame_y != -100).any()):
        return frame_logits.sum() * 0.0
    return torch.nn.functional.cross_entropy(frame_logits.reshape(-1, frame_logits.shape[-1]),
                                             frame_y, ignore_index=-100)


def bench_batches(model, loader, opt, ctc, device, grad_clip, frame_w: float, n: int) -> dict:
    """Time n training batches (after 3 warm-up batches): for choosing the thread count."""
    model.train()
    times = []
    for i, batch in enumerate(loader):
        if i >= n + 3:
            break
        t0 = time.time()
        x, x_lens = batch["x"].to(device), batch["x_lens"].to(device)
        if frame_w > 0:
            lp, fl = model(x, x_lens, return_frame=True)
            loss = weighted_ctc(ctc, lp, batch, x_lens, device) + frame_w * frame_loss(fl, batch["frame_y"].to(device))
        else:
            lp = model(x, x_lens)
            loss = weighted_ctc(ctc, lp, batch, x_lens, device)
        opt.zero_grad(); loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if i >= 3:
            times.append(time.time() - t0)
    per = float(np.mean(times))
    return {"threads": torch.get_num_threads(), "seconds_per_batch": round(per, 3),
            "batches_per_epoch": len(loader), "estimated_epoch_minutes": round(per * len(loader) / 60, 1)}


def load_init_checkpoint(model, path: str) -> None:
    """Fine-tuning: copy the weights of a trained model. Only a missing frame head is allowed
    (it is new); anything else that does not fit is an error."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"init checkpoint has weights this model does not: {unexpected}"
    assert all(k.startswith("frame_out") for k in missing), f"init checkpoint misses {missing}"
    print(f"fine-tuning from {path} (new, random: {missing or 'nothing'})")


def train_one_epoch(model, loader, opt, ctc, device, grad_clip, frame_loss_weight: float = 0.0):
    """One pass over the training set. Returns (mean total loss, mean CTC loss,
    mean frame loss); the frame loss is 0 when frame_loss_weight is 0."""
    model.train()
    total, total_ctc, total_frame, n = 0.0, 0.0, 0.0, 0
    for batch in loader:
        x, x_lens = batch["x"].to(device), batch["x_lens"].to(device)
        if frame_loss_weight > 0:
            lp, frame_logits = model(x, x_lens, return_frame=True)        # (B, T, C) each
        else:
            lp = model(x, x_lens)                                        # (B, T, C)
        loss_ctc = weighted_ctc(ctc, lp, batch, x_lens, device)
        loss_frame = torch.zeros((), device=lp.device)
        if frame_loss_weight > 0:
            # one letter per frame; -100 (no label: padding, iSign frames) is skipped
            loss_frame = frame_loss(frame_logits, batch["frame_y"].to(device))
        loss = loss_ctc + frame_loss_weight * loss_frame
        opt.zero_grad()
        loss.backward()
        if grad_clip:                                             # 0 = no clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        total += loss.item() * len(x)
        total_ctc += loss_ctc.item() * len(x)
        total_frame += loss_frame.item() * len(x)
        n += len(x)
    return total / n, total_ctc / n, total_frame / n


def main(args) -> bool:
    """Train + test one run. Returns True if the run is finished, False if it stopped at
    the --deadline (resume later)."""
    cfg = setup_run(load_config(args.config), args.split, args.seed)
    frame_w = setup_frame_loss(cfg)
    tc = cfg["train"]
    if args.max_epochs:
        tc["max_epochs"] = args.max_epochs
    res_dir, ckpt_dir = Path(cfg["run"]["results_dir"]), Path(cfg["run"]["ckpt_dir"])
    if (res_dir / "metrics.json").exists() and not args.time_epochs:
        print(f"already finished: {res_dir}/metrics.json (delete it to run again)")
        return True
    # default: one thread per physical core. On this laptop's hybrid CPU fewer is faster
    # (see results/speed/profile_mlp_bilstm.md), so the laptop runs use --threads 2.
    torch.set_num_threads(args.threads or physical_cores())
    device = get_device(args.device)
    git_at_start = git_info()               # the code that actually runs (logged in run_info.json)
    leak_check(cfg)
    set_seed(args.seed)

    train_ds, val_ds, test_ds = make_datasets(cfg)
    eval_bs = tc.get("eval_batch_size", tc["batch_size"])
    val_loader = make_loader(val_ds, eval_bs)
    model = build_model(cfg["model"], train_ds.feature_dim, NUM_CLASSES, cfg["preprocess"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = make_scheduler(opt, tc)
    ctc = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True, reduction=tc.get("ctc_reduction", "mean"))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.split} seed {args.seed} | train {len(train_ds)} val {len(val_ds)} "
          f"test {len(test_ds)} | features {train_ds.feature_dim} | params {n_params:,} | {device}")

    state = {"epoch": 0, "best_cer": float("inf"), "best_epoch": 0, "bad_epochs": 0, "log": []}
    last = ckpt_dir / "last.pt"
    resuming = args.resume and last.exists()
    if tc.get("init_checkpoint") and not resuming:
        load_init_checkpoint(model, tc["init_checkpoint"])
    if args.bench_batches:
        loader = make_loader(train_ds, tc["batch_size"], shuffle=True, num_workers=tc["num_workers"],
                             seed=args.seed)
        print(json.dumps(bench_batches(model, loader, opt, ctc, device, tc["grad_clip"], frame_w,
                                       args.bench_batches)), flush=True)
        return True
    if resuming:
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); set_rng_state(ck["rng"])
        state = ck["state"]
        print(f"resumed from {last} after epoch {state['epoch']}")
    if not args.time_epochs:
        res_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(cfg, open(res_dir / "config.yaml", "w"), sort_keys=False)

    if tc.get("init_checkpoint") and not resuming and not args.time_epochs:
        # epoch 0 = the starting model: fine-tuning must beat it to replace best.pt
        cer0 = scores(predict(model, val_loader, device))["cer_greedy"]
        state.update(best_cer=cer0, best_epoch=0)
        state["log"].append({"epoch": 0, "val_cer_greedy": round(cer0, 5), "lr": tc["lr"]})
        torch.save({"model": model.state_dict(), "epoch": 0, "val_cer": cer0}, ckpt_dir / "best.pt")
        print(f"epoch   0  (starting model)  val CER {cer0:.4f}", flush=True)

    max_epochs = args.time_epochs or tc["max_epochs"]
    def keep_going() -> bool:
        # CTC models output only blanks for the first epochs (val CER stays 1.0), so early
        # stopping may only start after `min_epochs`
        if state["epoch"] >= max_epochs:
            return False
        min_ep = tc.get("min_epochs", 0)
        if state["epoch"] < min_ep:
            return True
        if tc.get("patience_after_min_epochs", False):
            # fine-tuning: only epochs after min_epochs count as "bad" (otherwise a model that
            # is still recovering towards its starting score stops right at min_epochs)
            return state["epoch"] - max(state["best_epoch"], min_ep) < tc["patience"]
        return state["bad_epochs"] < tc["patience"]

    while keep_going():
        last_secs = state["log"][-1].get("seconds_total", 0) if state["log"] else 0
        if args.deadline and time.time() + last_secs > args.deadline:
            # time limit (Kaggle/Colab sessions end after a few hours; or the overnight run's
            # 05:30 budget): last.pt is already saved, so the same command with --resume
            # continues from here
            print(f"time limit: stopping after epoch {state['epoch']} (the next epoch would end "
                  f"after the deadline); run again with --resume to continue", flush=True)
            if not args.finish_at_deadline:
                return False
            break
        epoch = state["epoch"] + 1
        t0 = time.time()
        # a new shuffle order each epoch, fixed by (seed, epoch): also right after a resume
        # optional warm-up: the learning rate grows linearly over the first epochs (attention
        # models are unstable with a full-size step at the very start). Computed from the
        # epoch number, so it is also right after a resume.
        if epoch <= tc.get("warmup_epochs", 0):
            for g in opt.param_groups:
                g["lr"] = tc["lr"] * epoch / tc["warmup_epochs"]
        loader = make_loader(train_ds, tc["batch_size"], shuffle=True,
                             num_workers=tc["num_workers"], seed=args.seed * 10_000 + epoch)
        loss, loss_ctc, loss_frame = train_one_epoch(model, loader, opt, ctc, device,
                                                     tc["grad_clip"], frame_w)
        t_train = time.time() - t0
        val_cer = scores(predict(model, val_loader, device))["cer_greedy"]
        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            # not during the all-blank phase of a fresh model (fine-tuning sets
            # lr_schedule_start: 0, because it has no such phase)
            if epoch >= tc.get("lr_schedule_start", tc.get("min_epochs", 0)):
                sched.step(val_cer)
        else:
            sched.step()
        improved = val_cer < state["best_cer"]
        if improved:
            state.update(best_cer=val_cer, best_epoch=epoch, bad_epochs=0)
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        state["log"].append({"epoch": epoch, "train_loss": round(loss, 5),
                             "train_ctc": round(loss_ctc, 5), "train_frame": round(loss_frame, 5),
                             "val_cer_greedy": round(val_cer, 5),
                             "lr": opt.param_groups[0]["lr"], "seconds_train": round(t_train, 1),
                             "seconds_total": round(time.time() - t0, 1)})
        extra = f" (ctc {loss_ctc:.4f} frame {loss_frame:.4f})" if frame_w else ""
        print(f"epoch {epoch:3d}  loss {loss:.4f}{extra}  val CER {val_cer:.4f}{' *' if improved else ''}  "
              f"lr {opt.param_groups[0]['lr']:.1e}  {time.time() - t0:.1f}s", flush=True)
        if args.time_epochs:
            continue
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_cer": val_cer}, ckpt_dir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": rng_state(), "state": state}, last)
        pd.DataFrame(state["log"]).to_csv(res_dir / "log.csv", index=False)

    if args.time_epochs:
        secs = [r["seconds_total"] for r in state["log"]]
        print(json.dumps({"seconds_per_epoch": secs, "device": device,
                          "threads": torch.get_num_threads()}))
        return

    # ---- test with the best checkpoint
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device)["model"])
    t0 = time.time()
    pred = predict(model, make_loader(test_ds, eval_bs), device, beam_width=tc["beam_width"])
    metrics = {"split": args.split, "seed": args.seed, **scores(pred),
               "best_epoch": state["best_epoch"], "best_val_cer_greedy": state["best_cer"],
               "epochs_run": state["epoch"], "n_params": n_params,
               "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
               "train_minutes": round(sum(r.get("seconds_total", 0) for r in state["log"]) / 60, 1),
               "test_seconds": round(time.time() - t0, 1), "device": device}
    pd.DataFrame(pred).to_csv(res_dir / "predictions.csv", index=False)
    save_run_info(res_dir, cfg, metrics, git=git_at_start)
    json.dump(metrics, open(res_dir / "metrics.json", "w"), indent=1)   # written last = "finished"
    print(json.dumps(metrics, indent=1))
    return True


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from last.pt if it exists")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--threads", type=int, default=0,
                   help="CPU threads for torch (0 = number of physical cores)")
    p.add_argument("--deadline", type=float, default=0,
                   help="unix time; stop cleanly (between epochs) after it. 0 = no limit")
    p.add_argument("--max-epochs", type=int, default=0, help="override train.max_epochs")
    p.add_argument("--time-epochs", type=int, default=0,
                   help="only run this many epochs to measure the time; saves nothing")
    p.add_argument("--bench-batches", type=int, default=0,
                   help="only time this many training batches (thread benchmark); saves nothing")
    p.add_argument("--finish-at-deadline", action="store_true",
                   help="at the --deadline, test best.pt and write metrics.json (training ends)")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
