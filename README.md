# Die Türsteher – Verweildauer von Bienen auf dem Flugbrett

> Trainierter Bienendetektor mit Tracking misst, wie lange einzelne Bienen auf dem Flugbrett verweilen.
> Verweildauern werden per Überlebenszeitanalyse ausgewertet, um durchlaufende von verharrenden Bienen zu unterscheiden.

Course: Intelligence Engineering (Prof. Dr.-Ing. Mark Schutera), presentation 01.12.2026.
Dataset: [mrkschtr/thehiveisreal](https://huggingface.co/datasets/mrkschtr/thehiveisreal), CC-BY-NC-4.0, cite as *Schutera, Mark, thehiveisreal (2026)*.

## Project layout

```
environment.yml         conda environment for the MacBook (M4 Pro)
requirements.txt        pip install (Kaggle)
src/tuersteher/data.py  dataset helpers: metadata, runs, selective download, frame reading
scripts/00_check_env.py         is this machine ready?
scripts/01_inspect_dataset.py   metadata.csv vs. dataset card, contiguous runs
scripts/02_download_sequences.py  download selected sequences only
scripts/03_extract_frames.py    sample frames + contact sheet
notebooks/kaggle_smoke_test.ipynb  same checks on a Kaggle GPU
data/     (git-ignored) raw videos, frames
reports/  generated overviews and contact sheets
```

## Setup (one time, about 30 min)

### 1. Hugging Face access (the dataset is gated)
1. Log in on huggingface.co, open the [dataset page](https://huggingface.co/datasets/mrkschtr/thehiveisreal) and accept the conditions.
2. Create a **read token**: a password-like key that lets scripts download in your name (the browser uses your login, scripts need the token). "Read" means it can only download, never change anything.
   Profile picture → Settings → Access Tokens → Create new token → type **Read** → name e.g. `tuersteher-mac` → Create → copy it right away (it is shown only once).
3. Later, in the activated environment: `hf auth login` and paste the token. It is stored in your user folder, not in the project.
   Never put the token into code, Git, chat or Notion. For Kaggle, create a second token `tuersteher-kaggle`, so each can be revoked separately.

### 2. Local environment on the MacBook

**Option A – pyenv + venv (recommended, simplest).** OpenCV decodes the videos with its own bundled FFmpeg, so no system FFmpeg is needed.
Any Python from 3.10 to 3.12 works. This project uses **3.12.3** (already installed via pyenv).
```bash
cd ~/Dev/DHBWcode/thehiveisreal
pyenv local 3.12.3        # pins the version for this folder (.python-version, git-ignored)
python --version          # must show 3.12.3
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
hf auth login
```

**Option B – conda (only if you want torchcodec / the official `datasets` video loader).** torchcodec needs a system FFmpeg and has known problems with Homebrew's FFmpeg on Apple Silicon; conda-forge's FFmpeg works.
```bash
brew install miniforge && conda init zsh   # then open a new terminal
conda env create -f environment.yml
conda activate tuersteher
hf auth login
```

**Check everything:**
```bash
python scripts/00_check_env.py
```
Every critical line must say `OK`. `torchcodec` and `FFmpeg on PATH` are optional; OpenCV decodes the videos either way.

### 3. Kaggle (GPU for training runs)
1. Kaggle account; verify your phone number (needed for GPU and internet in notebooks).
2. Settings → Secrets (inside a notebook: Add-ons → Secrets): add `HF_TOKEN` with your Hugging Face token.
3. Upload `notebooks/kaggle_smoke_test.ipynb`, set Accelerator = GPU T4 and Internet = on, keep the notebook **private**, run all.
4. Free quota is about 30 GPU-hours per week with a session time limit, so check `nvidia-smi` and stop sessions you don't need.

## How to run the scripts

All scripts run in a **terminal**. The terminal inside VS Code and the macOS Terminal app are the same thing; VS Code is more convenient because code and terminal sit side by side.

1. VS Code → File → Open Folder → `~/Dev/DHBWcode/thehiveisreal`
2. Cmd+Shift+P → "Python: Select Interpreter" → choose `./.venv/bin/python`
3. Terminal → New Terminal. With the interpreter selected, VS Code activates `.venv` automatically; you see `(.venv)` at the start of the prompt. If not: `source .venv/bin/activate`
4. Run scripts from the project folder, e.g. `python scripts/00_check_env.py`

Every new terminal needs the activated `.venv` (step 3). Without `(.venv)` in the prompt, the packages are missing.

## Phase 0 workflow

```bash
python scripts/01_inspect_dataset.py          # metadata.csv, checks, runs -> reports/dataset_overview.md
python scripts/02_download_sequences.py --sample   # 3 sequences, about 280 MB
python scripts/03_extract_frames.py           # 1 frame/s -> data/frames/, contact sheets -> reports/
```

Whole dataset (9.29 GB of videos), overview without single PNGs:
```bash
python scripts/02_download_sequences.py --all
python scripts/03_extract_frames.py --sheets-only --step 300   # 1 frame every 5 s, contact sheets only
```
Never export all frames as PNG: one frame is about 3.5 MB, all 172,800 frames would be about 608 GB.
The script stops PNG export for more than 5 videos unless `--force` is given. Later steps read frames directly from the videos.

## Git (private repo, code only)

`.gitignore` keeps data, videos, models, `.venv` and secrets out. Check before the first commit:
```bash
git init
git status                # data/, .venv/ and *.mp4 must NOT be listed
git add .
git commit -m "Project skeleton: setup, dataset inspection, frame extraction"
```
Then a private GitHub repo, either
- with GitHub CLI: `gh repo create thehiveisreal --private --source=. --push`, or
- on github.com: New repository → name `thehiveisreal` → **Private** → no README → create, then run the two `git remote add` / `git push` lines GitHub shows.

## Rules we keep
- Data never goes into Git or any public place (licence and gate).
- Never concatenate sequences across recordings; consecutive indices within one recording are contiguous.
- Splits by recording or time block, never by frame (data leakage).
- No LLM or foundation model as judge for validation; test labels are checked by hand.
