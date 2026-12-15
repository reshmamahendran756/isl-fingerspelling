"""Run one config on several splits x seeds, one run after the other.

    python -m src.run_experiments --config configs/baseline_mlp.yaml
    python -m src.run_experiments --config configs/baseline_mlp.yaml --splits standard --seeds 0

Finished runs (results/.../metrics.json exists) are skipped, and unfinished ones are
resumed from their last.pt, so after a crash, a reboot or a Colab timeout you just start
the same command again. `--hours 11` stops cleanly (between two epochs) after 11 hours,
before a Kaggle session (12 h) is killed. Each run also prints to the console; for a background run use
scripts/run_background.sh, which writes everything to a log file.
"""
import argparse
import time

from src.train import RUN_SPLITS, SPLITS, main as train_main, parse_args as train_args

SEEDS = [0, 1, 2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--splits", nargs="+", default=RUN_SPLITS, choices=SPLITS,
                   help="default: standard + folds 1-3 (fold 3 = official_signer)")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0, help="0 = number of physical cores")
    p.add_argument("--hours", type=float, default=0, help="stop cleanly after this many hours (0 = no limit)")
    a = p.parse_args()
    deadline = time.time() + a.hours * 3600 if a.hours else 0
    jobs = [(s, seed) for s in a.splits for seed in a.seeds]
    for i, (split, seed) in enumerate(jobs, start=1):
        t0 = time.time()
        print(f"\n===== run {i}/{len(jobs)}: {split} seed {seed} =====", flush=True)
        finished = train_main(train_args(["--config", a.config, "--split", split, "--seed", str(seed),
                                          "--resume", "--device", a.device, "--threads", str(a.threads),
                                          "--deadline", str(deadline)]))
        if not finished:
            print(f"===== time limit: stopped during run {i}/{len(jobs)}; start the same command "
                  f"again to resume =====", flush=True)
            return
        print(f"===== run {i}/{len(jobs)} done in {(time.time() - t0) / 60:.1f} min =====", flush=True)


if __name__ == "__main__":
    main()
