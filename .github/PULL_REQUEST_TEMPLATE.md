## What changed and why
<!-- One or two sentences. Title in Conventional Commits form: feat: / fix: / docs: / test: / refactor: / chore: -->

## How it was tested
<!-- Commands you ran and their result, e.g. python -m pytest -m "not data and not browser" -q -> N passed -->

## Results
<!-- Only numbers from real runs, with the results/ file they come from. Write "none" if no results changed. -->

## Checklist
- [ ] README/CHANGELOG/docs updated (CHANGELOG entry under Unreleased; README and the matching
      docs/ file if features, setup, commands, results, structure or limitations changed)
- [ ] `requirements.txt` updated if packages changed
- [ ] `.gitignore` updated if new generated / large / private files appear
- [ ] Tests added or updated if behaviour changed; `python -m pytest -m "not data and not browser" -q` passes
- [ ] `bash scripts/safety_check.sh` passes (no data, faces, weights or secrets tracked)
- [ ] No test signer / test video in training; `data/realworld/` not used for training, validation or tuning
- [ ] New results are mean ± std over 3 seeds (or clearly marked as a single-seed check)
