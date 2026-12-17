# Contributing

Thanks for helping! This is a research project: correctness and honest numbers matter
more than speed. Please read [CLAUDE.md](CLAUDE.md) (project rules) once.

## Setup
```bash
git clone https://github.com/reshmamahendran756/isl-fingerspelling.git isl-fingerspelling && cd isl-fingerspelling
python3.11 -m venv .venv && source .venv/bin/activate      # Python 3.10 or 3.11
pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch
pip install -r requirements.txt -r requirements-dev.txt
sudo apt install ffmpeg                  # video reading + Whisper
bash scripts/install_hooks.sh            # pre-commit hook (once per clone)
```
Data: see [docs/DATASET.md](docs/DATASET.md). Never commit it.

## Code style
- Simple, readable code with docstrings and comments; no clever tricks.
- Paths relative to the repo root (never `/home/...` or `/content/...`); must run on CPU
  (local) and GPU (Colab/Kaggle).
- Seeds via `src/utils/seed.py`; every run logs config, git commit and metrics
  (`src/utils/run_log.py`).
- Every model / preprocessing part switchable from YAML (needed for ablations).
- Data rules: `data/realworld/` is TEST ONLY; keypoint files keep the missing-mask; the
  leak check must pass.

## Tests
```bash
python -m pytest -m "not data and not browser" -q   # fast unit tests (what CI and the hook run)
python -m pytest -q                                 # + tests that need data/ and models/ (local)
playwright install chromium                         # once, for the browser tests
python -m pytest tests/test_demo_e2e.py -v          # end-to-end demo tests in Chromium
bash scripts/safety_check.sh                        # nothing private tracked (--history: all commits)
```
Mark a new test `@pytest.mark.data` if it needs files that are not in git, and
`@pytest.mark.browser` if it needs a browser, so CI skips it.

## Branches and commits
- Branch from `main`: `feat/<short-name>`, `fix/<short-name>`, `docs/<short-name>`,
  `exp/<short-name>` (experiments).
- Commit messages: [Conventional Commits](https://www.conventionalcommits.org/):
  ```
  <type>(<optional scope>): <short summary in the imperative>

  <optional body: what and why>
  ```
  Types: `feat:` new feature · `fix:` bug fix · `docs:` documentation · `test:` tests ·
  `refactor:` no behaviour change · `perf:` speed · `exp:` experiment config / results ·
  `chore:` tooling, dependencies, CI. Examples:
  `feat(app): add Hindi caption toggle`, `fix(data): keep NaN mask after resampling`,
  `exp: MLP-BiLSTM standard split, 3 seeds`.

## Keep the docs in sync (same commit)
- `CHANGELOG.md`: an entry under **[Unreleased]** (the hook blocks code/config commits without one).
- `README.md` if features, setup, commands, results, structure or limitations change.
- The matching `docs/` file: `ARCHITECTURE.md`, `DATASET.md`, `RESULTS.md`, `DEMO.md`.
- `requirements.txt` if packages change; `.gitignore` if new generated / large / private files appear.
- Results: only real numbers, with the `results/` file they come from; mean ± std over 3 seeds.

## Never commit
ISL-FS videos, keypoints, caches, model weights, face images (crops, screenshots,
overlays), `data/realworld/` recordings, `.env` or any API key/token. The hook and
`scripts/safety_check.sh` check this; if something slipped in, `git rm --cached <file>`
and ask before rewriting history.
