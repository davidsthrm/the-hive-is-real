"""Dataset helpers for mrkschtr/thehiveisreal.

Facts from the dataset card (checked 22.10.2026):
- 96 sequences, exactly 1800 frames each (30.03 s @ 59.94 fps), 1080x1920, H.264
- recording 2123: 75 sequences (indices 015-089), recording 2125: 21 sequences (000-020)
- unique key is `sequence_id`; order by (source_recording, sequence_index)
- consecutive indices within ONE recording are frame-contiguous; never concatenate across recordings
- files: metadata.csv and videos/rec<REC>_seq<IDX:03d>.mp4 (gated: accept conditions on Hugging Face first)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ID = "mrkschtr/thehiveisreal"
REPO_TYPE = "dataset"

EXPECTED = {
    "n_sequences": 96,
    "n_frames": 1800,
    "fps": 59.94,
    "recordings": {2123: 75, 2125: 21},
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"


def video_relpath(source_recording: int, sequence_index: int) -> str:
    """Repository path of one sequence, following the observed naming scheme."""
    return f"videos/rec{int(source_recording)}_seq{int(sequence_index):03d}.mp4"


def download_metadata(local_dir: Path = RAW_DIR) -> Path:
    """Download metadata.csv (about 10 kB). Needs access to the gated dataset."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=REPO_ID, repo_type=REPO_TYPE, filename="metadata.csv", local_dir=local_dir
    )
    return Path(path)


def load_metadata(csv_path: Path) -> pd.DataFrame:
    """Load metadata.csv, sorted by (source_recording, sequence_index), with a video path column."""
    df = pd.read_csv(csv_path)
    required = {"sequence_id", "source_recording", "sequence_index"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv lacks expected columns {sorted(missing)}; found {list(df.columns)}")

    # Use a file column if the CSV provides one, otherwise derive the path from the naming scheme.
    file_col = next((c for c in ("file_name", "video", "path", "filename") if c in df.columns), None)
    if file_col is not None:
        df["video_relpath"] = df[file_col].astype(str)
    else:
        df["video_relpath"] = [
            video_relpath(r, i) for r, i in zip(df["source_recording"], df["sequence_index"])
        ]
    return df.sort_values(["source_recording", "sequence_index"]).reset_index(drop=True)


def contiguous_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Group sequences into frame-contiguous runs (same recording, consecutive indices).

    Runs never cross recordings. Returns one row per run.
    """
    rows = []
    for rec, g in df.groupby("source_recording", sort=True):
        idx = g["sequence_index"].astype(int).tolist()
        start = prev = idx[0]
        for i in idx[1:] + [None]:
            if i is None or i != prev + 1:
                n = prev - start + 1
                rows.append({"source_recording": rec, "first_index": start, "last_index": prev, "n_sequences": n})
                if i is not None:
                    start = i
            if i is not None:
                prev = i
    runs = pd.DataFrame(rows)
    if "duration_s" in df.columns:
        mean_dur = df["duration_s"].mean()
        runs["approx_minutes"] = (runs["n_sequences"] * mean_dur / 60).round(1)
    return runs


def download_sequences(df: pd.DataFrame, sequence_ids: list[str], local_dir: Path = RAW_DIR) -> list[Path]:
    """Download selected sequences only (each about 90-100 MB)."""
    from huggingface_hub import hf_hub_download

    sel = df[df["sequence_id"].astype(str).isin([str(s) for s in sequence_ids])]
    if len(sel) != len(set(sequence_ids)):
        found = set(sel["sequence_id"].astype(str))
        raise ValueError(f"Unknown sequence_id(s): {sorted(set(map(str, sequence_ids)) - found)}")
    paths = []
    for rel in sel["video_relpath"]:
        p = hf_hub_download(repo_id=REPO_ID, repo_type=REPO_TYPE, filename=rel, local_dir=local_dir)
        paths.append(Path(p))
    return paths


def probe_video(path: Path) -> dict:
    """Read basic properties with OpenCV (bundles its own FFmpeg, so it works without torchcodec)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}")
    info = {
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS), 2),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def read_frames(path: Path, frame_indices: list[int]):
    """Yield (index, BGR image) for the requested frame indices, decoded with OpenCV.

    Reads sequentially and keeps only requested frames: exact for H.264 and fast enough for sampling.
    """
    import cv2

    wanted = sorted(set(int(i) for i in frame_indices))
    if not wanted:
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}")
    target = iter(wanted)
    nxt = next(target)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i == nxt:
            yield i, frame
            nxt = next(target, None)
            if nxt is None:
                break
        i += 1
    cap.release()
