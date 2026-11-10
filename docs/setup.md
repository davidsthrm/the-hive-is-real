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

### 3. Kaggle (GPU for training runs)
1. Kaggle account; verify your phone number (needed for GPU and internet in notebooks).
2. Settings → Secrets (inside a notebook: Add-ons → Secrets): add `HF_TOKEN` with your Hugging Face token.
3. Upload `notebooks/kaggle_smoke_test.ipynb`, set Accelerator = GPU T4 and Internet = on, keep the notebook **private**, run all.
4. Free quota is about 30 GPU-hours per week with a session time limit, so check `nvidia-smi` and stop sessions you don't need.
