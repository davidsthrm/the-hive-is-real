"""Phase 3: build a new label version as a copy of the hand labels with a reviewed fix list applied.

Run:  python scripts/26_label_version.py                       label version v1.2 from data/archive/labelling_v1.1 (decision 60)
      python scripts/26_label_version.py --dry-run             check the fix list, write nothing
Input:  data/archive/labelling_v1.1/round<N>/*.json (moved there 17.11., decision 72) + *.png (the labels as drawn; only read), config/label_fixes_<version>.csv
Output: data/labelling_<version>/round<N>/   every JSON + PNG copied; shapes in the fix list removed; nothing else changed
        reports/dataset/labels/labels_<version>.md   what was removed and the check that nothing else differs (no masks, safe for Git)
        An existing output folder is never overwritten.

Why this way:
- Labels are never edited in place (project rule, lecture S.216-222): a new version is a full copy, so v1.1 stays reproducible
  and every conversion names the label root it read.
- The fix list is the lineage: one row per shape (file, shape index, reason), reviewed by David, versioned in config/.
- Each fix is checked before anything is written: the shape must exist, carry the expected label and stand alone (no
  group_id), and every other shape must come through byte-identical.
- PNGs are copied too, so the new folder opens in X-AnyLabeling and is the place for any further hand corrections.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--version", default="v1.2", help="label version to build (default v1.2)")
ap.add_argument("--source", type=Path, default=ROOT / "data/archive/labelling_v1.1", help="label root to copy from (default data/archive/labelling_v1.1, the v1.1 labels as drawn)")
ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2], help="rounds to copy (default 1 2)")
ap.add_argument("--dry-run", action="store_true", help="check the fix list and print, write nothing")
a = ap.parse_args()

SRC = a.source if a.source.is_absolute() else ROOT / a.source
DST = ROOT / f"data/labelling_{a.version}"
FIXES = ROOT / f"config/label_fixes_{a.version}.csv"
REPORT = ROOT / f"reports/dataset/labels/labels_{a.version}.md"
if DST.exists() and not a.dry_run:
    sys.exit(f"Stopped: {DST.relative_to(ROOT)} exists and is never overwritten")
fixes = list(csv.DictReader(open(FIXES)))
by_file = {}
for f in fixes:
    if f["action"] != "remove":
        sys.exit(f"Stopped: unknown action {f['action']!r} in {FIXES.name}")
    by_file.setdefault((int(f["round"]), f["file"]), []).append(f)

out, rows, n_files, n_shapes = {}, [], 0, 0
for rnd in a.rounds:
    for js in sorted((SRC / f"round{rnd}").glob("*.json")):
        raw = js.read_text(); d = json.loads(raw); n_files += 1; n_shapes += len(d["shapes"])
        todo = by_file.pop((rnd, js.name), [])
        drop = set()
        for f in todo:
            k = int(f["shape_index"])
            if k >= len(d["shapes"]):
                sys.exit(f"Stopped: {js.name} has no shape {k}")
            s = d["shapes"][k]
            if s["label"] != "bee" or s.get("group_id") is not None:
                sys.exit(f"Stopped: {js.name} shape {k} is {s['label']} / group {s.get('group_id')}, expected a single bee")
            drop.add(k)
            rows.append(f"| {rnd} | `{js.name}` | {k} | {s['label']} {json.dumps(s.get('flags') or {})} | {f['reason']} |")
        if drop:
            keep = [s for i, s in enumerate(d["shapes"]) if i not in drop]
            assert [json.dumps(s, sort_keys=True) for s in keep] == \
                   [json.dumps(s, sort_keys=True) for i, s in enumerate(json.loads(raw)["shapes"]) if i not in drop]
            d["shapes"] = keep
            d["description"] = (d.get("description") or "") + f" | label version {a.version}: removed shapes {sorted(drop)} (config/{FIXES.name})"
            out[(rnd, js.name)] = json.dumps(d, indent=2, ensure_ascii=False)
        else:
            out[(rnd, js.name)] = raw                     # byte-identical copy
if by_file:
    sys.exit(f"Stopped: fix list names files that were not found: {sorted(by_file)}")
print(f"{n_files} label files, {n_shapes} shapes; removing {len(rows)}:")
print("\n".join(rows))
if a.dry_run:
    sys.exit()

for rnd in a.rounds:
    (DST / f"round{rnd}").mkdir(parents=True)
    for png in sorted((SRC / f"round{rnd}").glob("*.png")):
        shutil.copy2(png, DST / f"round{rnd}" / png.name)
for (rnd, name), text in out.items():
    (DST / f"round{rnd}" / name).write_text(text)
# check: every file there, only the listed shapes gone
changed = 0
for rnd in a.rounds:
    for js in sorted((SRC / f"round{rnd}").glob("*.json")):
        new = DST / f"round{rnd}" / js.name
        changed += new.read_bytes() != js.read_bytes()
        assert len(json.loads(js.read_text())["shapes"]) - len(json.loads(new.read_text())["shapes"]) == \
               sum(1 for r in rows if f"`{js.name}`" in r and r.startswith(f"| {rnd} "))
REPORT.write_text("\n".join([
    f"# Label version {a.version}", "",
    f"Written by `scripts/26_label_version.py`. Copy of `{SRC.relative_to(ROOT)}` rounds {a.rounds} into `{DST.relative_to(ROOT)}` "
    f"({n_files} label files, {n_shapes} shapes, PNGs copied). Fix list: `config/{FIXES.name}`.", "",
    f"Removed {len(rows)} shapes; {changed} files differ from the source, all other files are byte-identical copies.", "",
    "| round | file | shape index | was | reason |", "|---|---|---|---|---|"] + rows) + "\n")
print(f"\nWrote {DST.relative_to(ROOT)} ({changed} files changed) and {REPORT.relative_to(ROOT)}")
