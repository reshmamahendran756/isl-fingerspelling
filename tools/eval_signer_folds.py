"""Signer-independent evaluation table (ISL-FS only): folds 1-3 + the standard split.

For every finished run (best.pt = best epoch on that fold's VALIDATION CER), the TEST clips
are decoded three ways:
    greedy, beam (width 10), beam + spelling LM.
The LM settings are NOT tuned here: alpha / beta are the ones chosen for the epoch-84 model
on the STANDARD validation set (results/overnight/val_comparison.json). The LM itself is
built per split from that split's TRAIN transcripts only (+ iSign labels + public names):
    data/lm/char_lm_all_<fold>.json      (python -m tools.build_char_lm --split <fold>)
because the standard train set holds clips of every fold's test signer.

Fold 3 (test signer_02) has exactly the same clips as official_signer: it is reported
under both names.

    python -m tools.eval_signer_folds                    # laptop runs (*_laptop configs)
    python -m tools.eval_signer_folds --where kaggle     # runs trained by the Kaggle notebook

Outputs: results/signer_independent/eval_<where>.json and summary_<where>.md
(per-clip texts stay local: results/signer_independent/*_hyps.json, .gitignore).
"""
import argparse
import json
import statistics

import yaml
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.data.text import decode
from src.utils.char_lm import CharNgramLM
from src.utils.metrics import beam_search_decode, cer, greedy_decode
from tools.compare_decoding import compute_log_probs

FOLDS = ["signer_independent_fold1", "signer_independent_fold2", "signer_independent_fold3"]
TEST_SIGNER = {"signer_independent_fold1": "signer_00", "signer_independent_fold2": "signer_01",
               "signer_independent_fold3": "signer_02"}
# variant -> {where: run folder name}; results/runs/<name>/<split>/seed0, checkpoints/<name>/...
VARIANTS = {
    "base (word CTC)": {"laptop": "baseline_mlp_laptop", "kaggle": "baseline_mlp"},
    "base + frame loss 0.3": {"laptop": "baseline_mlp_frameloss_laptop", "kaggle": "baseline_mlp_frameloss"},
}
PUBLISHED = {"standard": 0.051, "signer_independent_fold3": 0.143}   # ISL-FS project page
OUT = Path("results/signer_independent")


def tuned_lm_settings() -> dict:
    """alpha / beta chosen for the epoch-84 model on STANDARD validation (never on test)."""
    comp = json.load(open("results/overnight/val_comparison.json"))
    row = next(r for r in comp["rows"] if r["model"] == "epoch84" and r["tta"] == "none" and r["lm"])
    return {"alpha": row["lm"]["alpha"], "beta": row["lm"]["beta"],
            "source": "results/overnight/val_comparison.json (epoch84, no TTA)"}


def lm_path(split: str) -> str:
    """The LM built from THIS split's train texts; refuse any other (leak guard)."""
    path = "data/lm/char_lm_all.json" if split == "standard" else f"data/lm/char_lm_all_{split}.json"
    check_lm_split(CharNgramLM.load(path).meta, split, path)
    return path


def check_lm_split(meta: dict, split: str, path: str = "") -> None:
    """The LM's meta says whose train texts are in it (older standard LMs have no field)."""
    built_from = meta.get("split", "standard")
    assert built_from == split, (f"{path} was built from the {built_from} train texts, not {split}: "
                                 f"run  python -m tools.build_char_lm --split {split}")


def _decode(job):
    """Worker: one (run, setting) -> CER, exact words, texts."""
    key, setting, clips, path, lm_cfg = job
    lm = CharNgramLM.load(path) if setting == "beam_lm" else None
    if setting == "greedy":
        hyps = [decode(greedy_decode(lp)).strip() for _, _, lp in clips]
    else:
        hyps = [decode(beam_search_decode(lp, 10, lm=lm, alpha=lm_cfg["alpha"] if lm else 0.0,
                                          beta=lm_cfg["beta"] if lm else 0.0)).strip()
                for _, _, lp in clips]
    refs = [r for _, r, _ in clips]
    return key, setting, {"cer": cer(refs, hyps), "exact": int(sum(a == b for a, b in zip(refs, hyps))),
                          "n": len(refs)}, hyps


def stop_reason(metrics: dict, train_cfg: dict) -> str:
    """Why training ended: early stopping (patience epochs without a better val CER after
    min_epochs), the max_epochs limit, or else the time budget (--deadline)."""
    run, best = metrics["epochs_run"], metrics["best_epoch"]
    if run >= train_cfg["max_epochs"]:
        return "max epochs"
    if run >= train_cfg.get("min_epochs", 0) and run - best >= train_cfg["patience"]:
        return "early stopping"
    return "time budget"


def fmt(r: dict | None) -> str:
    return "–" if r is None else f"{r['cer']:.4f} ({r['exact']}/{r['n']})"


def main(args) -> None:
    lm_cfg = tuned_lm_settings()
    runs, jobs = {}, []
    for variant, where in VARIANTS.items():
        name = where[args.where]
        for split in ["standard"] + FOLDS:
            res_dir = Path(f"results/runs/{name}/{split}/seed0")
            ckpt = Path(f"checkpoints/{name}/{split}/seed0/best.pt")
            if not (res_dir / "metrics.json").exists() or not ckpt.exists():
                continue                         # not trained (yet), or not finished
            metrics = json.load(open(res_dir / "metrics.json"))
            train_cfg = yaml.safe_load(open(res_dir / "config.yaml"))["train"]
            clips, _ = compute_log_probs(str(ckpt), str(res_dir / "config.yaml"), "test", (1.0,),
                                         threads=args.threads)
            key = f"{variant}|{split}"
            runs[key] = {"variant": variant, "split": split, "run": str(res_dir),
                         "best_epoch": metrics["best_epoch"], "epochs_run": metrics["epochs_run"],
                         "stopped_by": stop_reason(metrics, train_cfg),
                         "best_val_cer_greedy": metrics["best_val_cer_greedy"],
                         "train_minutes": metrics.get("train_minutes"), "n_train": metrics.get("n_train"),
                         "uids": [u for u, _, _ in clips], "refs": [r for _, r, _ in clips]}
            path = lm_path(split)
            jobs += [(key, s, clips, path, lm_cfg) for s in ("greedy", "beam", "beam_lm")]
            print(f"{key}: {len(clips)} test clips, best epoch {metrics['best_epoch']}", flush=True)
    assert runs, f"no finished run found for --where {args.where}"

    hyps = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for key, setting, r, h in ex.map(_decode, jobs):
            runs[key][setting] = r
            hyps[f"{key}|{setting}"] = h
            print(f"{key} {setting}: CER {r['cer']:.4f}, exact {r['exact']}/{r['n']}", flush=True)

    # mean over the 3 folds (only when all 3 are there); spread = std over FOLDS (1 seed)
    summary = {}
    for variant in VARIANTS:
        fold_runs = [runs.get(f"{variant}|{f}") for f in FOLDS]
        if all(fold_runs):
            summary[variant] = {s: {"mean_cer": statistics.mean(r[s]["cer"] for r in fold_runs),
                                    "std_cer_over_folds": statistics.stdev(r[s]["cer"] for r in fold_runs),
                                    "exact": sum(r[s]["exact"] for r in fold_runs),
                                    "n": sum(r[s]["n"] for r in fold_runs)}
                                for s in ("greedy", "beam", "beam_lm")}

    OUT.mkdir(parents=True, exist_ok=True)
    out = {"where": args.where, "seed": 0, "lm": lm_cfg, "beam_width": 10,
           "runs": {k: {x: v for x, v in r.items() if x not in ("uids", "refs")} for k, r in runs.items()},
           "mean_over_folds": summary, "published": PUBLISHED}
    json.dump(out, open(OUT / f"eval_{args.where}.json", "w"), indent=1)
    json.dump({"runs": {k: {"uid": r["uids"], "reference": r["refs"]} for k, r in runs.items()},
               "hyps": hyps}, open(OUT / f"eval_{args.where}_hyps.json", "w"))
    (OUT / f"summary_{args.where}.md").write_text(table(out))
    print(table(out))


def ep(r: dict) -> str:
    return f"{r['best_epoch']} / {r['epochs_run']} ({r['stopped_by']})"


def table(out: dict) -> str:
    """The markdown table: per fold, the mean of the 3 folds, and the standard split."""
    lm = out["lm"]
    lines = [f"# Signer-independent evaluation, ISL-FS only (seed 0, runs: {out['where']})", "",
             "CER (exact words / test clips). Test decoding: greedy, beam 10, beam 10 + spelling LM "
             f"(alpha {lm['alpha']}, beta {lm['beta']}, tuned on STANDARD validation; the LM of each "
             "split uses only that split's train texts + iSign labels + public names).", ""]
    for variant in VARIANTS:
        rows = [(k, r) for k, r in out["runs"].items() if r["variant"] == variant]
        if not rows:
            continue
        lines += [f"## {variant}", "",
                  "| Split | Test signer | Train clips | Best / run epochs (stopped by) | Greedy | Beam | Beam + LM |",
                  "|---|---|---|---|---|---|---|"]
        for split in FOLDS:
            r = out["runs"].get(f"{variant}|{split}")
            if r:
                name = split.replace("signer_independent_", "") + (" (= official_signer)" if split.endswith("3") else "")
                lines.append(f"| {name} | {TEST_SIGNER[split]} | {r['n_train']} | {ep(r)} | "
                             f"{fmt(r.get('greedy'))} | {fmt(r.get('beam'))} | {fmt(r.get('beam_lm'))} |")
        m = out["mean_over_folds"].get(variant)
        if m:
            cell = lambda s: f"**{m[s]['mean_cer']:.4f}** ± {m[s]['std_cer_over_folds']:.4f} ({m[s]['exact']}/{m[s]['n']})"
            lines.append(f"| **mean of 3 folds** | – | – | – | {cell('greedy')} | {cell('beam')} | {cell('beam_lm')} |")
        r = out["runs"].get(f"{variant}|standard")
        if r:
            lines.append(f"| standard (same signers in train/test) | all 3 | {r['n_train']} | {ep(r)} | "
                         f"{fmt(r.get('greedy'))} | {fmt(r.get('beam'))} | {fmt(r.get('beam_lm'))} |")
        lines.append("")
    lines += ["± = std over the 3 folds (1 seed each), not over seeds.", "",
              "## Published ISL-FS-Dense keypoint MLP-BiLSTM (ISL-FS project page; not our run)", "",
              f"standard {PUBLISHED['standard']:.1%}, official signer split {PUBLISHED['signer_independent_fold3']:.1%} CER. "
              "Compare with our fold 3 (= official_signer). Differences: they trained with frame-level "
              "letter labels + word labels (our 'frame loss' variant is the closest), RTMPose keypoints "
              "(we use MediaPipe), unknown layer sizes and decoding; we drop 2 digit clips (496 vs 498 "
              "test clips) and collapse double spaces in the reference text.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--where", default="laptop", choices=["laptop", "kaggle"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    main(p.parse_args())
