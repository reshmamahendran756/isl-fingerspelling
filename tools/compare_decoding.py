"""Compare decoding set-ups of one checkpoint on ISL-FS VALIDATION (or, at the very end, test).

For one model it computes the CTC log-probabilities of every clip once (optionally with
test-time augmentation, TTA), then decodes them in several ways:
    greedy, beam (width 10), beam + character LM for every (variant, alpha, beta) in a grid.

Choices (LM variant, alpha, beta, TTA, model) are made on --split val ONLY. --split test is
for the final report, with settings fixed beforehand (--alpha/--beta single values).

    python -m tools.compare_decoding --model models/final_best.pt --config models/final_config.yaml \\
        --tag epoch84 --split val --lm all islfs --alpha 0.1 0.2 0.3 0.5 --beta 0 0.5 1 2
    python -m tools.compare_decoding ... --tta 0.9 1.0 1.1 --tag epoch84_tta

Output: results/lm/decoding_<tag>_<split>.json (+ a summary line per setting on stdout).
Log-probabilities are cached in data/cache/logprobs/ (delete to recompute).
"""
import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.text import NUM_CLASSES, decode
from src.utils.char_lm import CharNgramLM
from src.utils.metrics import beam_search_decode, cer, greedy_decode

CACHE = Path("data/cache/logprobs")
OUT = Path("results/lm")


def compute_log_probs(model_path, config_path, split, speeds, threads=2, mode="logprob"):
    """[(uid, reference, (T, C) log-probs)] for every clip of the split (ISL-FS only)."""
    from src.data.dataset import ISLFSDataset
    from src.infer import model_log_probs
    from src.models import build_model
    torch.set_num_threads(threads)
    cfg = yaml.safe_load(open(config_path))
    cfg["data"]["use_isign"] = False                       # val / test are ISL-FS only anyway
    cfg["data"]["letter_labels"] = False
    ds = ISLFSDataset(cfg, split)
    model = build_model(cfg["model"], ds.feature_dim, NUM_CLASSES, cfg["preprocess"])
    sd = torch.load(model_path, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(sd, strict=False)                # a fine-tuned model may have a frame head
    model.eval()
    out, t0 = [], time.time()
    for uid in ds.uids:
        coords, mask = ds.cache[uid]
        out.append((uid, ds.text[uid], model_log_probs(model, coords, mask, ds.pcfg, speeds, mode)))
    ms = 1000 * (time.time() - t0) / max(len(out), 1)
    return out, ms


def _decode_one(job):
    """Worker: decode all clips with one setting. job = (setting dict, clips, lm paths)."""
    setting, clips, lm_paths = job
    lm = CharNgramLM.load(lm_paths[setting["lm"]]) if setting.get("lm") else None
    t0 = time.time()
    hyps = [decode(beam_search_decode(lp, 10, lm=lm, alpha=setting.get("alpha", 0.0),
                                      beta=setting.get("beta", 0.0))).strip() for _, _, lp in clips]
    refs = [r for _, r, _ in clips]
    return {**setting, "cer": cer(refs, hyps), "exact": int(sum(a == b for a, b in zip(refs, hyps))),
            "decode_ms_per_clip": round(1000 * (time.time() - t0) / len(clips), 1),
            "hyps": hyps}


def fingerprint(path: str) -> str:
    """Changes whenever the checkpoint file changes (a training run rewrites best.pt)."""
    st = Path(path).stat()
    return f"{st.st_size}-{int(st.st_mtime)}"


def pick_best(rows: list) -> dict | None:
    """Best LM grid point: lowest CER; ties are broken by the mean CER of its grid neighbours
    (next alpha / beta up and down, same LM variant), i.e. the steadiest region wins."""
    if not rows:
        return None
    lo = min(r["cer"] for r in rows)
    tied = [r for r in rows if abs(r["cer"] - lo) < 1e-9]
    if len(tied) == 1:
        return tied[0]

    def neighbour_mean(r):
        alphas = sorted({x["alpha"] for x in rows if x["lm"] == r["lm"]})
        betas = sorted({x["beta"] for x in rows if x["lm"] == r["lm"]})
        ia, ib = alphas.index(r["alpha"]), betas.index(r["beta"])
        near = [(alphas[ia + d], r["beta"]) for d in (-1, 1) if 0 <= ia + d < len(alphas)] + \
               [(r["alpha"], betas[ib + d]) for d in (-1, 1) if 0 <= ib + d < len(betas)]
        vals = [x["cer"] for x in rows if x["lm"] == r["lm"] and (x["alpha"], x["beta"]) in near]
        return sum(vals) / len(vals) if vals else 1.0
    return min(tied, key=lambda r: (neighbour_mean(r), r["alpha"], r["beta"]))


def main(args):
    torch.set_num_threads(args.threads)
    speeds = tuple(args.tta) if args.tta else (1.0,)
    CACHE.mkdir(parents=True, exist_ok=True)
    tta_tag = '-'.join(map(str, speeds)) + (f"_{args.tta_mode}" if len(speeds) > 1 else "")
    cache = CACHE / f"{args.tag}_{args.split}_{tta_tag}_{fingerprint(args.model)}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        clips, model_ms = list(z["clips"]), float(z["model_ms"])
    else:
        clips, model_ms = compute_log_probs(args.model, args.config, args.split, speeds, args.threads,
                                            args.tta_mode)
        np.savez(cache, clips=np.array(clips, dtype=object), model_ms=model_ms)
    refs = [r for _, r, _ in clips]

    res = {"model": args.model, "model_fingerprint": fingerprint(args.model), "config": args.config,
           "split": args.split, "tta_speeds": speeds, "lm_grid": [args.lm, args.alpha, args.beta],
           "tta_mode": args.tta_mode if len(speeds) > 1 else None,
           "n_clips": len(clips), "model_ms_per_clip": round(model_ms, 1),
           "greedy": {"cer": cer(refs, [decode(greedy_decode(lp)).strip() for _, _, lp in clips])}}
    lm_paths = {v: f"data/lm/char_lm_{v}.json" for v in args.lm}
    settings = [{"lm": None}] + [{"lm": v, "alpha": a, "beta": b}
                                 for v, a, b in itertools.product(args.lm, args.alpha, args.beta)]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_decode_one, [(s, clips, lm_paths) for s in settings]))
    res["beam"] = {k: v for k, v in rows[0].items() if k != "hyps"}
    res["beam_lm"] = sorted(({k: v for k, v in r.items() if k != "hyps"} for r in rows[1:]),
                            key=lambda r: (r["cer"], r["alpha"], r["beta"]))
    best = pick_best(res["beam_lm"])
    res["best_lm"] = best
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"decoding_{args.tag}_{args.split}.json"
    if args.save_hyps:          # per-clip texts: a separate file that stays local (.gitignore)
        hyps = {"uid": [u for u, _, _ in clips], "reference": refs, "beam": rows[0]["hyps"]}
        if best:
            hb = next(r for r in rows[1:] if all(r[k] == best[k] for k in ("lm", "alpha", "beta")))
            hyps["beam_lm_best"] = hb["hyps"]
        json.dump(hyps, open(out.with_name(out.stem + "_hyps.json"), "w"), indent=1)
    json.dump(res, open(out, "w"), indent=1)
    print(f"{args.tag} {args.split} tta={speeds}: greedy {res['greedy']['cer']:.4f}  beam {res['beam']['cer']:.4f}"
          + (f"  best LM {best['lm']} a={best['alpha']} b={best['beta']}: {best['cer']:.4f}" if best else "")
          + f"  (model {model_ms:.0f} ms/clip) -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--tta", type=float, nargs="*", default=None, help="speeds, e.g. 0.9 1.0 1.1")
    p.add_argument("--tta-mode", default="logprob", choices=["logprob", "prob"])
    p.add_argument("--lm", nargs="*", default=[], help="LM variants (data/lm/char_lm_<v>.json)")
    p.add_argument("--alpha", type=float, nargs="*", default=[0.3])
    p.add_argument("--beta", type=float, nargs="*", default=[1.0])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--save-hyps", action="store_true")
    main(p.parse_args())
