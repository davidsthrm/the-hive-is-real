# Setup – Die Türsteher

Moved unchanged from the old README on 10.11.2026.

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

**pyenv needs `xz` before it builds Python** (`brew install xz`), otherwise Python lacks the `lzma` module and `import torchvision` (used by Ultralytics) fails. Check with `.venv/bin/python -c "import lzma, torchvision"`. If it fails: `pyenv install --force 3.12.3`; the existing `.venv` keeps working (found 10.11.2026).

### 3. Kaggle (GPU for training runs)
1. Kaggle account; verify your phone number (needed for GPU and internet in notebooks).
2. Settings → Secrets (inside a notebook: Add-ons → Secrets): add `HF_TOKEN` with your Hugging Face token.
3. Upload `notebooks/kaggle_smoke_test.ipynb`, set Accelerator = GPU T4 and Internet = on, keep the notebook **private**, run all.
4. Free quota is about 30 GPU-hours per week with a session time limit, so check `nvidia-smi` and stop sessions you don't need.

### 4. Training the detector on Kaggle (decision 54)
Only train + val go to Kaggle, as one **private** dataset (decision 34). Kaggle's own docs could not be read on 10.11.2026, so the notebook finds its data itself and unzips if needed.
1. **Pack on the Mac** (about 40 MB, no test data inside):
   ```bash
   cd ~/Dev/DHBWcode/thehiveisreal/data/converted
   zip -r -X ~/Desktop/tuersteher-trainval-img2.zip v1.1_round1_reviewed_img2/yolo v1.1_round1_reviewed_img2_crowdclass/yolo -x '*.cache' '*.DS_Store'
   ```
2. **Dataset:** kaggle.com → Create → New Dataset → drop the zip → title `tuersteher-trainval-img2` → visibility **Private** → licence "Other" (or CC BY-NC 4.0) → Create. On the dataset page check that the Data tab shows the two folders. Then delete the zip from the Desktop.
3. **Notebook:** Create → New Notebook → File → Import Notebook → `notebooks/train_yolo26seg.ipynb`. Right panel: Add Input → Your Datasets → `tuersteher-trainval-img2`; Session options: Accelerator **GPU T4** (one GPU is used), Internet **on**. Keep it private.
4. **Check, then run:** run cells 1–3 by hand (pip install, settings, dataset found: it prints `grey {'train': 10, 'val': 12}` and the same for `crowdclass`). Then Save Version → **Save & Run All (Commit)**; it runs in the background (4 runs; about 5 s per epoch, so at most ~30 min per run). A run that crashes is skipped and named at the end (`failed_runs.json`, cell 5 then stops with an error); if a run shows `batch reduced`, the GPU was short of memory, tell Claude.
5. **Download:** notebook → Versions → the finished version → Output → `tuersteher_runs.zip`. On the Mac:
   ```bash
   cd ~/Dev/DHBWcode/thehiveisreal
   mkdir -p data/models && unzip ~/Downloads/tuersteher_runs.zip -d data/models/ && rm ~/Downloads/tuersteher_runs.zip
   ```
   The zip holds weights and training plots with dataset pixels: it stays in `data/` (git-ignored). Unpacked by Finder, it lands in `data/models/tuersteher_runs/<run>/` (first session, 11.11.); use that path below.
6. **Score each run on val** (CPU, about 1 min each):
   ```bash
   .venv/bin/python scripts/24_predict.py --run data/models/tuersteher_runs/y26s_grey_n10_s0
   .venv/bin/python scripts/22_eval_masks.py --pred data/predictions/y26s_grey_n10_s0_val.json --compare data/predictions/baseline_val.json --log
   .venv/bin/python scripts/25_figures.py      # charts + error overlays into reports/phase3/figures/
   ```
