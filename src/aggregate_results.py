"""Collect the metrics.json of every finished run into one table (mean +- std over seeds).

    python -m src.aggregate_results --runs results/runs/baseline_mlp --model mlp_bilstm \
        --out results/baselines.csv

Writes two files:
  <out>              summary: one row per (model, split, decoding) with mean and std over seeds,
                     plus "signer_independent (mean of 3 folds)" rows
  <out>_runs.csv     every single run (so every number can be traced to its run folder)

official_signer: it holds exactly the same segments as signer_independent_fold3 (checked
in make_splits), so it is not trained separately; its rows are fold 3's rows, labelled
"official_signer (= fold 3)".

How the signer-independent average is made: for each seed, average the test CER over the
3 folds; then report mean +- std of those per-seed averages over the seeds. Only seeds
that have finished all 3 folds count. std is the sample standard deviation (ddof=1).
Rows with fewer than 3 seeds are marked in the column `complete` = False.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

FOLDS = ["signer_independent_fold1", "signer_independent_fold2", "signer_independent_fold3"]


def collect(runs_dir: Path, model: str) -> pd.DataFrame:
    """One row per finished run."""
    rows = []
    for f in sorted(runs_dir.glob("*/seed*/metrics.json")):
        m = json.load(open(f))
        rows.append({"model": model, "split": m["split"], "seed": m["seed"],
                     "cer_greedy": m["cer_greedy"], "cer_beam": m["cer_beam"],
                     "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                     "train_minutes": m["train_minutes"], "device": m["device"],
                     "run_dir": str(f.parent)})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame, n_seeds: int = 3) -> pd.DataFrame:
    rows = []
    for (model, split), g in runs.groupby(["model", "split"]):
        for dec in ("greedy", "beam"):
            v = g[f"cer_{dec}"]
            rows.append({"model": model, "split": split, "decoding": dec, "n_seeds": len(v),
                         "cer_mean": v.mean(), "cer_std": v.std(ddof=1) if len(v) > 1 else float("nan"),
                         "complete": len(v) >= n_seeds})
    # signer-independent: per seed, mean over the 3 folds
    for model, g in runs[runs["split"].isin(FOLDS)].groupby("model"):
        per_seed = g.pivot_table(index="seed", columns="split", values=["cer_greedy", "cer_beam"])
        for dec in ("greedy", "beam"):
            t = per_seed[f"cer_{dec}"].dropna()               # seeds with all 3 folds only
            if t.shape[1] < 3 or t.empty:
                continue
            v = t.mean(axis=1)
            rows.append({"model": model, "split": "signer_independent (mean of 3 folds)",
                         "decoding": dec, "n_seeds": len(v), "cer_mean": v.mean(),
                         "cer_std": v.std(ddof=1) if len(v) > 1 else float("nan"),
                         "complete": len(v) >= n_seeds})
    # the official signer-independent split = fold 3 (same segments)
    for r in [r for r in rows if r["split"] == "signer_independent_fold3"]:
        rows.append({**r, "split": "official_signer (= fold 3)"})
    out = pd.DataFrame(rows)
    out["cer_mean_std"] = [f"{m * 100:.1f} ± {s * 100:.1f} %" if s == s else f"{m * 100:.1f} % (1 seed)"
                           for m, s in zip(out["cer_mean"], out["cer_std"])]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="e.g. results/runs/baseline_mlp")
    p.add_argument("--model", required=True, help="name written in the table")
    p.add_argument("--out", default="results/baselines.csv")
    a = p.parse_args()
    runs = collect(Path(a.runs), a.model)
    if runs.empty:
        print("no finished runs yet")
        return
    out = Path(a.out)
    # keep the rows of OTHER models already in the file (e.g. HandReader next to MLP-BiLSTM)
    old_runs = out.with_name(out.stem + "_runs.csv")
    if old_runs.exists():
        prev = pd.read_csv(old_runs)
        runs = pd.concat([prev[prev["model"] != a.model], runs], ignore_index=True)
    summary = summarise(runs)
    runs.to_csv(old_runs, index=False)
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
