# Setup – Die Türsteher

## Setup (one time, about 30 min)

### 1. Hugging Face access (the dataset is gated)
1. Log in on huggingface.co, open the [dataset page](https://huggingface.co/datasets/mrkschtr/thehiveisreal) and accept the conditions.
2. Create a **read token**: a password-like key that lets scripts download in your name (the browser uses your login, scripts need the token). "Read" means it can only download, never change anything.
   Profile picture → Settings → Access Tokens → Create new token → type **Read** → name e.g. `tuersteher-mac` → Create → copy it right away (it is shown only once).
3. Later, in the activated environment: `hf auth login` and paste the token. It is stored in your user folder, not in the project.
   Never put the token into code, Git, chat or Notion. For Kaggle, create a second token `tuersteher-kaggle`, so each can be revoked separately.

### 2. Local environment on the MacBook

OpenCV decodes the videos with its own bundled FFmpeg, so no system FFmpeg is needed. **Why one pinned decoder (decision 53):** a video stores compressed YUV colour; different decoders or versions convert it to pixels slightly differently. The PNGs exported on 05.11. differed from every decode today by a small systematic shift (mean 1.2–1.6 grey levels). Stays are measured on decoded video, so training images, test images and the video the pipeline runs on must come from the same decoder: `opencv-python==5.0.0.93` is pinned and all images were re-exported with it (`data/images_v2/`). OpenCV rather than torchcodec because every script already reads video with it and it ships its own FFmpeg (no system dependency).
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

**Check everything:**
```bash
python scripts/00_check_env.py
```
Every critical line must say `OK`. `torchcodec` and `FFmpeg on PATH` are optional; OpenCV decodes the videos either way. (A conda setup was dropped on 16.11.: only `.venv` is maintained.)

**pyenv needs `xz` before it builds Python** (`brew install xz`), otherwise Python lacks the `lzma` module and `import torchvision` (used by Ultralytics) fails. Check with `.venv/bin/python -c "import lzma, torchvision"`. If it fails: `pyenv install --force 3.12.3`; the existing `.venv` keeps working (found 10.11.2026).

**Font for all visuals (design system, decision 95):** charts and image text use IBM Plex Sans. Install it once (free, SIL Open Font License), then clear matplotlib's font cache:
```bash
brew install --cask font-ibm-plex-sans font-ibm-plex-mono
rm -rf ~/.matplotlib/fontlist-*.json
```
Check: `.venv/bin/python -c "import sys; sys.path.insert(0,'src'); from tuersteher import style; print(style.font_path(400))"` must print a path, not `None`. For the slides, embed the font in the .pptx (PowerPoint: Options, "Embed fonts in the file").

### 3. Kaggle (GPU for training runs)
1. Kaggle account; verify your phone number (needed for GPU and internet in notebooks).
2. Settings → Secrets (inside a notebook: Add-ons → Secrets): add `HF_TOKEN` with your Hugging Face token.
3. Upload `notebooks/kaggle_smoke_test.ipynb`, set Accelerator = GPU T4 and Internet = on, keep the notebook **private**, run all.
4. Free quota is about 30 GPU-hours per week with a session time limit, so check `nvidia-smi` and stop sessions you don't need.

### 4. Training the detector on Kaggle (decisions 54, 55, 61)
Only train + val go to Kaggle, as one **private** dataset (decision 34). The notebook finds its data itself. Every upload zip is kept in `data/archive/kaggle_upload/` (git-ignored) for traceability, with `MANIFEST.json` (sha256 of each zip and of every file inside, Kaggle dataset, session, notebook). Sessions 1 and 2 zipped to the Desktop and deleted the zip; both were rebuilt 16.11. from the unchanged conversions (every file older than the session's first run; data yaml and train list hashes match each run's `run_info.json`).

| Session | Model(s) | Kaggle dataset (private) | Zip in `data/archive/kaggle_upload/` (sha256, first 12) · contents (`data/converted/…/yolo`) | Notebook (git commit) | Weights |
|---|---|---|---|---|---|
| 1 (10.11.) | M1 pre-labelling: `y26s_grey_n10_s0/s1`, `y26s_crowdclass_n10_s0/s1` (decisions 54–56) | `tuersteher-trainval-img2` | `tuersteher-trainval-img2.zip` (`b2bc2751d92d`, rebuilt) · `v1.1_round1_reviewed_img2`, `v1.1_round1_reviewed_img2_crowdclass` | `train_yolo26seg.ipynb` @ `091e3d8` (committed right after the run, incl. the mask_ratio 4 fix the runs used) | `data/archive/models/tuersteher_runs/` |
| 2 (16.11.) | learning curve, detector v1 = `y26s_l12_n40_s0` (decisions 61, 63) | `tuersteher-trainval-v12` | `tuersteher-trainval-v12.zip` (`053bbbfc7188`, rebuilt) · `v1.2_round12_img2` | `train_yolo26seg.ipynb` @ `0f3a1e9` | `data/models/session2/` |
| 3 (from 16.11.) | comparison side track (decision 64) | `tuersteher-trainval-v12`, new version | + `v1.2_round12_img2_crowdclass.zip` (`b6c9a8adb9e5`), `v1.2_round12_img2_nocrowd.zip` (`3664f38f9a19`) | `compare_detectors.ipynb` | `data/archive/models/session3/` |

Session 1's zip command (from `data/converted/`, since 17.11. `data/archive/converted/`, decision 72) is `zip -r -X ../kaggle_upload/tuersteher-trainval-img2.zip v1.1_round1_reviewed_img2/yolo v1.1_round1_reviewed_img2_crowdclass/yolo -x '*.cache' '*.DS_Store'`; to rerun session 1, check out the notebook at `091e3d8` (`git show 091e3d8:notebooks/train_yolo26seg.ipynb > /tmp/train_session1.ipynb`). The steps below are session 2's; session 3 follows after step 5.
1. **Pack on the Mac** (about 45 MB, no test data inside):
   ```bash
   cd ~/Dev/DHBWcode/thehiveisreal/data/converted
   mkdir -p ../kaggle_upload && zip -r -X ../kaggle_upload/tuersteher-trainval-v12.zip v1.2_round12_img2/yolo -x '*.cache' '*.DS_Store'
   ```
2. **Dataset:** kaggle.com → Create → New Dataset → drop the zip → title `tuersteher-trainval-v12` → **Private** → licence "Other" → Create. Check the folder `v1.2_round12_img2/yolo` with `data_n10.yaml`, `data_n20.yaml`, `data_n40.yaml`. Keep the zip in `data/archive/kaggle_upload/` (see the table above).
3. **Notebook:** File → Import Notebook → `notebooks/train_yolo26seg.ipynb`. Add Input → Your Datasets → `tuersteher-trainval-v12`; Accelerator **GPU T4**, Internet **on**; keep it private.
4. **Check, then run:** run cells 1–3 by hand (cell 3 must print `n10 {'train': 10, 'val': 12}`, `n20 {'train': 20, …}`, `n40 {'train': 40, …}`), then Save Version → **Save & Run All (Commit)**. 6 runs (n10 / n20 / n40 × seeds 0, 1), roughly 2.5–3 h. A crashed run is named at the end (`failed_runs.json`); `batch reduced` in the log means the GPU ran short of memory: tell Claude.
5. **Download:** notebook → Versions → Output → `tuersteher_runs.zip`, then into a folder per session:
   ```bash
   cd ~/Dev/DHBWcode/thehiveisreal
   mkdir -p data/models/session2 && unzip ~/Downloads/tuersteher_runs.zip -d data/models/session2/ && rm ~/Downloads/tuersteher_runs.zip
   ```
   Weights and training plots contain dataset pixels: they stay in `data/` (git-ignored). Session 1 (M1) lies in `data/archive/models/tuersteher_runs/`.
   **Session 3 (detector comparison, decision 64):** the same dataset gets a new version; nothing is uploaded twice.
   - Pack the two comparison conversions (train + val only, checked for test frames):
     `cd data/converted && mkdir -p ../kaggle_upload && for n in v1.2_round12_img2_crowdclass v1.2_round12_img2_nocrowd; do zip -qr -X ../kaggle_upload/$n.zip $n/yolo -x '*.cache' '*.DS_Store'; done`
   - kaggle.com → `tuersteher-trainval-v12` → **New Version** → add both zips, **keep the existing file** (group A trains on `v1.2_round12_img2`) → Create. Keep the zips (traceability); set their `uploaded` date in `MANIFEST.json`.
   - Import `notebooks/compare_detectors.ipynb`, Add Input → `tuersteher-trainval-v12` (newest version), GPU T4, Internet on, private. First line of cell 2 `GROUP = "A"` → Save & Run All (~5 h); then `GROUP = "B"` → new version (~4 h).
   - Download `tuersteher_cmp_A.zip` / `_B.zip` from each version's Output: `mkdir -p data/archive/models/session3 && unzip ~/Downloads/tuersteher_cmp_A.zip -d data/archive/models/session3/` (same for B).
6. **Score each run on val** (CPU, ~1 min each; Claude does this in step F):
   ```bash
   .venv/bin/python scripts/24_predict.py --run data/models/session2/y26s_l12_n40_s0
   .venv/bin/python scripts/22_eval_masks.py --pred data/predictions/y26s_l12_n40_s0_val.json --compare data/predictions/baseline_val.json --log
   ```
   Scores land in `reports/detector/yolo26/eval/learning_curve/` (the default `--out`), the run log in `reports/detector/runs.csv`; charts via `scripts/25_figures.py`.
