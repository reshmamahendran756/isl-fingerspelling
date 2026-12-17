"""Record what produced a result: config, git commit, environment and metrics.

Every training / test run calls `save_run_info(out_dir, config, metrics)`, which writes
out_dir/run_info.json. With it, any number in the paper can be traced back to the exact
code and settings that produced it.
"""
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch


def git_info() -> dict:
    """Current commit hash and whether there are uncommitted changes."""
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    return {"commit": run("rev-parse", "HEAD"),
            "uncommitted_changes": run("status", "--porcelain", "--untracked-files=no") != ""}


def relative_command(argv: list[str] | None = None) -> str:
    """The command line, with paths inside the current folder written relative to it.

    sys.argv[0] is an absolute path (e.g. /home/<user>/.../src/train.py), which would put
    a personal folder name into result files that are committed to git."""
    argv = list(sys.argv if argv is None else argv)
    cwd = Path.cwd().resolve()
    out = []
    for a in argv:
        p = Path(a)
        if p.is_absolute():
            try:
                a = str(p.resolve().relative_to(cwd))
            except ValueError:
                pass                                  # outside the repo: keep as it is
        out.append(a)
    return " ".join(out)


def save_run_info(out_dir, config: dict, metrics: dict, git: dict | None = None) -> Path:
    """Write run_info.json with config, git state, versions, time and metrics.
    `git`: pass git_info() taken when the run STARTED (a long run may otherwise record a
    commit made while it was running); default = the git state now."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "command": relative_command(),
        "git": git if git is not None else git_info(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "config": config,
        "metrics": metrics,
    }
    path = out / "run_info.json"
    path.write_text(json.dumps(info, indent=1))
    return path
