"""Run logging: result files must not leak personal paths."""
from pathlib import Path

from src.utils.run_log import relative_command


def test_run_info_command_has_no_absolute_repo_path():
    """run_info.json must not contain the user's home folder (it is committed to git)."""
    script = str(Path.cwd().resolve() / "src" / "train.py")
    assert relative_command([script, "--seed", "0"]) == "src/train.py --seed 0"
    assert relative_command(["/opt/x.py"]) == "/opt/x.py"
