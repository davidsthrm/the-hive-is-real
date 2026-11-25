"""Phase 2 step 3: example close-ups for the annotation policy draft.

Run:  python scripts/12_policy_examples.py
Output: reports/dataset/exploration/policy/E<n>_<name>.jpg   one close-up per example (3x, ROI border in yellow)
        reports/dataset/exploration/policy/examples_sheet.jpg all examples on one sheet
Sources are the step-1 crops (frame 900 of each sequence); boxes are in crop coordinates.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
from tuersteher import style

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "reports/dataset/exploration/crops"
OUT = ROOT / "reports/dataset/exploration/policy"
STRIP_Y0 = {2123: 700, 2125: 680}          # crop offset from step 1
ROI = json.loads((ROOT / "config/roi.json").read_text())["recordings"]
ZOOM = 3

# (id, name, sequence, x0, y0, x1, y1) in crop coordinates
EXAMPLES = [
    ("E1", "touching_bees_crowd",      "rec2123_seq060", 580, 100, 880, 220),
    ("E2", "half_in_slit",             "rec2125_seq020", 420, 50, 600, 170),
    ("E3", "cut_by_image_border",      "rec2125_seq007", 0, 140, 150, 320),
    ("E4", "bee_behind_plate_hole",    "rec2125_seq007", 850, 95, 1010, 175),
    ("E5", "bee_on_hive_wall",         "rec2123_seq031", 780, 60, 920, 180),
    ("E6", "occluded_by_pole",         "rec2123_seq031", 30, 120, 210, 230),
    ("E7", "hard_shadows",             "rec2123_seq016", 370, 150, 560, 260),
    ("E8", "on_front_edge",            "rec2123_seq016", 560, 230, 720, 330),
    ("E9", "flying_blurred",           "rec2123_seq033", 360, 270, 510, 400),
    ("E10", "in_grass_outside_roi",    "rec2123_seq016", 240, 290, 350, 400),
    ("E11", "spread_wings",            "rec2125_seq007", 230, 100, 390, 280),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    for eid, name, seq, x0, y0, x1, y1 in EXAMPLES:
        rec = int(seq[3:7])
        img = cv2.imread(str(CROPS / f"{seq}.jpg"))
        poly = np.array(ROI[str(rec)]["polygon"], np.int32) - [0, STRIP_Y0[rec]]
        cut = img[y0:y1, x0:x1]
        big = cv2.resize(cut, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        p = ((poly - [x0, y0]) * ZOOM).astype(np.int32)
        cv2.polylines(big, [p], True, style.bgr("paper"), 2, cv2.LINE_AA)        # ROI = paper hairline everywhere
        big = style.caption(big, f"{seq} f900 x{x0}-{x1} y{y0 + STRIP_Y0[rec]}-{y1 + STRIP_Y0[rec]}", size=16, color="ink-2")
        big = style.caption(big, f"{eid} {name}", size=22, weight=600)
        cv2.imwrite(str(OUT / f"{eid}_{name}.jpg"), big, [cv2.IMWRITE_JPEG_QUALITY, 92])
        tiles.append(big)
    # sheet: tiles scaled to a common height, wrapped into rows of max 1650 px
    H = 330
    tiles = [cv2.resize(t, (int(t.shape[1] * H / t.shape[0]), H)) for t in tiles]
    rows, row, w = [], [], 0
    for t in tiles:
        if w + t.shape[1] > 1650 and row:
            rows.append(row); row, w = [], 0
        row.append(cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=style.bgr("paper"))); w += t.shape[1] + 8
    rows.append(row)
    width = max(sum(t.shape[1] for t in r) for r in rows)
    sheet = np.vstack([cv2.copyMakeBorder(np.hstack(r), 0, 0, 0, width - sum(t.shape[1] for t in r),
                                          cv2.BORDER_CONSTANT, value=style.bgr("paper")) for r in rows])
    cv2.imwrite(str(OUT / "examples_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("sheet", sheet.shape[1], "x", sheet.shape[0], "->", OUT)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()   # --help never runs the script
    main()
