# Writes notebooks/train_kaggle.ipynb (edit here, then: python3 scripts/make_kaggle_notebook.py notebooks/train_kaggle.ipynb)
import json, sys
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md('''
# Train the baselines on a Kaggle GPU

What this notebook does (one session = at most about 11 hours of training):
1. finds the 3 uploaded files (private Kaggle dataset): `isl.bundle`, `isl_fs_data.tgz`, `handreader.tgz`
2. if you attached the output of an earlier run of this notebook: copies its checkpoints back, so
   unfinished runs **resume** and finished ones are skipped
3. measures the time per epoch of our Phase 5 model (2 epochs only, nothing is trained or kept)
4. **signer-independent evaluation** (`RUN_SIGNER_FOLDS = True`, the default now): MLP-BiLSTM
   with the base config (= the epoch-84 demo model's settings) on signer folds 3, 1, 2
   (fold 3 = official_signer), seed 0; then the same + frame loss 0.3
   (`configs/baseline_mlp_frameloss.yaml`); then the table with greedy / beam / beam + LM
   (`tools/eval_signer_folds.py --where kaggle`, needs the fold LMs packed in `isl_fs_data.tgz`).
   ISL-FS only. Each run's time per epoch is in the log.
5. (`RUN_MLP`, off by default) trains **MLP-BiLSTM**: 4 splits (standard, signer folds 1-3) × 3 seeds = 12 runs.
   Fold 3 (test signer_02) holds exactly the same clips as the official signer split, so
   it is run once and reported as both.
6. (`RUN_HANDREADER`, off by default) trains **HandReader-KP**: 1 seed on standard and fold 3 (= official_signer) = 2 runs
7. **both datasets** (`configs/train_both.yaml`, OFF by default: `RUN_BOTH = False`): our
   two-hand Conformer on ISL-FS train + the kept iSign segments (weight 0.5), frame loss
   lambda 0.3 on the ISL-FS clips; split standard only, 3 seeds. Needs the 4th upload
   `isign_data.tgz`. Validation and test stay ISL-FS only.
8. writes everything to `/kaggle/working/` (the only folder Kaggle keeps), and packs
   `/kaggle/working/results_for_laptop.zip`

It stops by itself (between two epochs) before the 12-hour Kaggle limit. Then run it again
(see the step-by-step guide in `results/phase4_summary.md`).

Settings: *Accelerator = GPU*, *Persistence = Files only* (optional). Internet is not needed.
''')
code('''
# 1. Settings
import glob, os, shutil, subprocess, time
START = time.time()
HOURS = 11.0                 # training budget for this session (Kaggle stops GPU sessions at 12 h)
WORK = '/kaggle/working'     # kept after the session: checkpoints, results, logs
REPO = '/tmp/isl-fingerspelling'   # code + data (not kept; rebuilt every session)
RUN_SIGNER_FOLDS = True      # folds 3, 1, 2 x seed 0: base, then + frame loss 0.3, then the table
RUN_FRAMELOSS = True         # the second variant (after the base runs)
RUN_MLP = False              # the full plan (standard + folds x 3 seeds); seed-0 runs above are reused
RUN_HANDREADER = False
RUN_BOTH = False             # ISL-FS + iSign (configs/train_both.yaml): only after the users' OK

def hours_left():
    """Hours of the budget still left (never below 0.05, so a run can at least save)."""
    return max(0.05, HOURS - (time.time() - START) / 3600)

def sh(cmd):
    """Run a shell command, show its output, stop the notebook if it fails
    (pipefail: a failing python in `python ... | tee | grep` also counts as a failure)."""
    print('$', cmd)
    subprocess.run(['bash', '-o', 'pipefail', '-c', cmd], check=True)
''')
code('''
# 2. Find the uploaded files anywhere under /kaggle/input
def find(name, kind='f'):
    for p in sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True)):
        if (kind == 'f' and os.path.isfile(p)) or (kind == 'd' and os.path.isdir(p)):
            return p
    return None

bundle = find('isl.bundle')
data_tgz = find('isl_fs_data.tgz')
hr_tgz = find('handreader.tgz')
isign_tgz = find('isign_data.tgz')   # optional: only for RUN_BOTH
# Kaggle sometimes unpacks .tgz files on upload: then look for the unpacked folders
data_dir = None if data_tgz else find('keypoints', 'd')
hr_dir = None if hr_tgz else find('HandReader', 'd')
print('bundle  :', bundle)
print('data    :', data_tgz or data_dir)
print('handrdr :', hr_tgz or hr_dir)
print('iSign   :', isign_tgz)
assert bundle, 'isl.bundle not found: did you add your dataset (Add Input)?'
assert data_tgz or data_dir, 'isl_fs_data.tgz not found'
''')
code('''
# 3. Code (from the git bundle, so every run logs the exact commit) + data
if not os.path.exists(REPO):
    sh(f'git clone -q {bundle} {REPO}')
os.chdir(REPO)
sh('git log --oneline -1')
if data_tgz:
    sh(f'tar -xzf {data_tgz} -C {REPO}')
else:   # unpacked by Kaggle: <somewhere>/data/keypoints -> copy the whole data/ folder
    sh(f'cp -r {os.path.dirname(data_dir)}/. {REPO}/data/')
if hr_tgz:
    sh(f'tar -xzf {hr_tgz} -C {REPO}')
elif hr_dir:
    sh(f'mkdir -p {REPO}/baselines && cp -r {hr_dir} {REPO}/baselines/')
if isign_tgz:
    sh(f'tar -xzf {isign_tgz} -C {REPO}')
    sh('ls data/keypoints/isign_fs | wc -l')  # expect 7682
sh('ls data/keypoints/isl_fs | wc -l')      # expect 1308
sh('ls data/raw/isl_fs_official')
''')
code('''
# 4. Checkpoints, results and logs live in /kaggle/working (kept after the session).
#    If the output of an earlier session is attached as input, copy it back first, so
#    finished runs are skipped and unfinished runs resume from last.pt.
for prev in sorted(glob.glob('/kaggle/input/**/checkpoints', recursive=True)):
    root = os.path.dirname(prev)
    if os.path.isdir(f'{root}/results/runs'):
        print('restoring earlier session from', root)
        for d in ['checkpoints', 'results/runs', 'logs']:
            if os.path.isdir(f'{root}/{d}'):
                os.makedirs(f'{WORK}/{d}', exist_ok=True)
                sh(f'cp -rn {root}/{d}/. {WORK}/{d}/')       # -n: never overwrite newer files
for d in ['checkpoints', 'results/runs', 'logs']:
    os.makedirs(f'{WORK}/{d}', exist_ok=True)
    if not os.path.islink(d):
        if os.path.isdir(d):
            sh(f'cp -rn {d}/. {WORK}/{d}/')     # e.g. committed results of earlier checks
        sh(f'rm -rf {d}')
        os.makedirs(os.path.dirname(d) or '.', exist_ok=True)
        os.symlink(f'{WORK}/{d}', d)
sh('ls results/runs checkpoints')
finished = glob.glob('results/runs/*/*/seed*/metrics.json')
print(len(finished), 'runs already finished')
''')
code('''
# 5. GPU + packages. Do NOT pip install requirements.txt (it pins mediapipe/numpy for
#    keypoint extraction, not needed here). torch, numpy, pandas, pyyaml, tqdm are pre-installed.
import torch
print('torch', torch.__version__, '| GPU:',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE: set Accelerator = GPU!')
sh('python -m pytest tests -q 2>&1 | tail -3')
''')
md('''
## Phase 5 model: time per epoch on this GPU (2 epochs, nothing is saved)
''')
code('''
if os.path.exists('configs/twohand_conformer.yaml'):
    sh('python -u -m src.train --config configs/twohand_conformer.yaml --split standard --seed 0 '
       '--time-epochs 2 2>&1 | tee logs/twohand_conformer_timing_kaggle.log | grep -E "epoch|seconds|Error"')
''')
md('''
## Signer-independent evaluation (ISL-FS only): folds 3, 1, 2, seed 0
Base config first (results/runs/baseline_mlp), then + frame loss 0.3
(results/runs/baseline_mlp_frameloss). Finished runs are skipped, unfinished ones resume.
''')
code('''
FOLDS = 'signer_independent_fold3 signer_independent_fold1 signer_independent_fold2'
if RUN_SIGNER_FOLDS:
    cfgs = ['configs/baseline_mlp.yaml'] + (['configs/baseline_mlp_frameloss.yaml'] if RUN_FRAMELOSS else [])
    for cfg in cfgs:
        if hours_left() > 0.1:
            sh(f'python -u -m src.run_experiments --config {cfg} --splits {FOLDS} --seeds 0 '
               f'--hours {hours_left():.2f} 2>&1 | tee -a logs/signer_folds_kaggle.log '
               f'| (grep --line-buffered -E "=====|epoch .*\\\\*|cer_|time limit|Error" || true)')
''')
code('''
# Table: greedy / beam / beam + spelling LM (alpha, beta from STANDARD validation; one LM per
# fold built from that fold's train texts only). Uses the finished runs only.
if RUN_SIGNER_FOLDS:
    missing = [f for f in FOLDS.split() if not os.path.exists(f'data/lm/char_lm_all_{f}.json')]
    assert not missing, f'fold LMs missing in isl_fs_data.tgz: {missing} (laptop: bash scripts/pack_for_colab.sh)'
    sh('python -u -m tools.eval_signer_folds --where kaggle 2>&1 | grep -v "^[WI]0000"')
    os.makedirs(f'{WORK}/results/signer_independent', exist_ok=True)
    sh(f'cp results/signer_independent/eval_kaggle.json results/signer_independent/summary_kaggle.md '
       f'{WORK}/results/signer_independent/')
''')
md('''
## MLP-BiLSTM: standard + folds 1-3, 3 seeds each
Only lines with a new best validation CER, and the run results, are shown; the full log is
`/kaggle/working/logs/baseline_mlp_kaggle.log`.
''')
code('''
if RUN_MLP:
    sh(f'python -u -m src.run_experiments --config configs/baseline_mlp.yaml --seeds 0 1 2 '
       f'--hours {hours_left():.2f} 2>&1 | tee -a logs/baseline_mlp_kaggle.log '
       f'| (grep --line-buffered -E "=====|epoch .*\\\\*|cer_|time limit|Error" || true)')
''')
md('''
## HandReader-KP: 1 seed, standard + fold 3 (= official_signer)
''')
code('''
if RUN_HANDREADER and os.path.isdir('baselines/HandReader') and hours_left() > 0.1:
    sh(f'python -u -m src.run_experiments --config configs/handreader_kp.yaml '
       f'--splits standard signer_independent_fold3 --seeds 0 --hours {hours_left():.2f} 2>&1 '
       f'| tee -a logs/handreader_kaggle.log '
       f'| (grep --line-buffered -E "=====|epoch .*\\\\*|cer_|time limit|Error" || true)')
else:
    print('HandReader skipped (switched off, code missing, or no time left)')
''')
md('''
## Both datasets: ISL-FS + iSign (configs/train_both.yaml), standard split, 3 seeds
Train = ISL-FS train + kept iSign segments (each iSign sample counts 0.5 in the loss); frame
loss lambda 0.3 on ISL-FS clips only; validation and test = ISL-FS only. The signer folds are
refused until the iSign signer labels exist.
''')
code('''
if RUN_BOTH and hours_left() > 0.1:
    assert isign_tgz, 'isign_data.tgz not found (bash scripts/pack_for_colab.sh on the laptop)'
    sh(f'python -u -m src.run_experiments --config configs/train_both.yaml --splits standard '
       f'--seeds 0 1 2 --hours {hours_left():.2f} 2>&1 | tee -a logs/train_both_kaggle.log '
       f'| (grep --line-buffered -E "=====|iSign|epoch .*\\\\*|cer_|time limit|Error" || true)')
else:
    print('train_both skipped (RUN_BOTH = False, or no time left)')
''')
md('''
## Results table + one zip file to download
''')
code('''
os.makedirs(f'{WORK}/results', exist_ok=True)
for name, model in [('baseline_mlp', 'mlp_bilstm'), ('handreader_kp', 'handreader_kp'),
                    ('train_both', 'twohand_conformer_both')]:
    if os.path.isdir(f'results/runs/{name}'):
        sh(f'python -m src.aggregate_results --runs results/runs/{name} --model {model} '
           f'--out {WORK}/results/baselines.csv')
sh(f'cd {WORK} && rm -f results_for_laptop.zip && zip -qr results_for_laptop.zip results logs '
   f'&& ls -lh results_for_laptop.zip')
print(len(glob.glob('results/runs/*/*/seed*/metrics.json')), 'runs finished in total;',
      f'{(time.time() - START) / 3600:.1f} h used in this session')
''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell{i:02d}"
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open(sys.argv[1], "w"), indent=1)
