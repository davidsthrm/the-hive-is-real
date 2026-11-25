"""Download metadata.csv, check it against the dataset card, and write a short overview.

Run:  python scripts/01_inspect_dataset.py            (downloads metadata.csv)
      python scripts/01_inspect_dataset.py --csv PATH (use a local copy)
Output: reports/dataset/overview/dataset_overview.md and data/raw/sequences.csv
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from tuersteher.data import EXPECTED, PROJECT_ROOT, RAW_DIR, contiguous_runs, download_metadata, load_metadata

ap = argparse.ArgumentParser()
ap.add_argument("--csv", type=Path, help="local metadata.csv instead of downloading")
args = ap.parse_args()

csv_path = args.csv or download_metadata()
df = load_metadata(csv_path)
runs = contiguous_runs(df)

checks = []


def expect(label, ok, detail):
    checks.append(("OK" if ok else "DIFFERS", label, detail))


expect("number of sequences", len(df) == EXPECTED["n_sequences"], f"{len(df)} (card: {EXPECTED['n_sequences']})")
per_rec = df.groupby("source_recording").size().to_dict()
expect("sequences per recording", per_rec == EXPECTED["recordings"], f"{per_rec} (card: {EXPECTED['recordings']})")
if "n_frames" in df.columns:
    vals = sorted(df["n_frames"].unique().tolist())
    expect("frames per sequence", vals == [EXPECTED["n_frames"]], f"{vals}")
if "fps" in df.columns:
    vals = sorted(df["fps"].round(2).unique().tolist())
    expect("fps", vals == [EXPECTED["fps"]], f"{vals}")
expect("sequence_id unique", df["sequence_id"].is_unique, f"{df['sequence_id'].nunique()} unique")

RAW_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(RAW_DIR / "sequences.csv", index=False)

lines = ["# Dataset overview (thehiveisreal)", "", f"Columns: {', '.join(df.columns)}", "", "## Checks against the dataset card", ""]
lines += [f"- **{s}** {label}: {d}" for s, label, d in checks]
lines += ["", "## Frame-contiguous runs (never concatenate across recordings)", "", runs.to_markdown(index=False), ""]
lines += ["## First rows", "", df.head(5).to_markdown(index=False), ""]
out = PROJECT_ROOT / "reports" / "dataset" / "overview" / "dataset_overview.md"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")

for s, label, d in checks:
    print(f"[{s:7}] {label}: {d}")
print("\nRuns:\n" + runs.to_string(index=False))
print(f"\nWrote {out}")
