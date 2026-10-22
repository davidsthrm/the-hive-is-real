"""Download selected sequences only (each about 90-100 MB), not the whole 9.29 GB.

Run:  python scripts/02_download_sequences.py --sample        (3 sequences, about 280 MB)
      python scripts/02_download_sequences.py --ids ID1 ID2   (specific sequence_ids)
      python scripts/02_download_sequences.py --all           (everything, 9.29 GB)
Needs data/raw/sequences.csv from 01_inspect_dataset.py.
"""

import argparse

import _bootstrap  # noqa: F401
import pandas as pd
from tuersteher.data import RAW_DIR, download_sequences

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--sample", action="store_true",
               help="2 consecutive sequences from recording 2123 (tests concatenation) + 1 from 2125")
g.add_argument("--ids", nargs="+", help="sequence_id values")
g.add_argument("--all", action="store_true")
args = ap.parse_args()

df = pd.read_csv(RAW_DIR / "sequences.csv")

if args.sample:
    r2123 = df[df["source_recording"] == 2123].head(2)
    r2125 = df[df["source_recording"] == 2125].head(1)
    ids = pd.concat([r2123, r2125])["sequence_id"].astype(str).tolist()
elif args.ids:
    ids = args.ids
else:
    ids = df["sequence_id"].astype(str).tolist()

print(f"Downloading {len(ids)} sequence(s): {ids}")
for p in download_sequences(df, ids):
    print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")
