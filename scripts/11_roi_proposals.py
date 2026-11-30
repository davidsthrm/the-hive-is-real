"""Phase 2 step 2: draw ROI border options and the proposed ROI on real frames.

Run:  python scripts/11_roi_proposals.py
Output: reports/dataset/roi/options_<rec>.jpg   border options on one crowded frame
        reports/dataset/roi/proposal_<rec>.jpg  proposed ROI on 5 frames spread over the run
        reports/dataset/roi/roi_candidates.json  all lines in full-resolution pixels (draft, not final)

Border lines were measured on bee-free median images (05.11.): strongest vertical brightness edge,
averaged over 100-px wide columns. Each line is given as y at x=0 and y at x=1079 (the board is slightly tilted).
Rec 2125: from seq 014 the board sits about 4 px lower and 3 px further right; every 2125 line below is the
union of both positions (+ 3 px), so one ROI covers the whole recording.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
from tuersteher import style

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "data/raw/videos"
OUT = ROOT / "reports/dataset/roi"
VIEW = {2123: (700, 1100), 2125: (680, 1120)}   # viewing strip, as in step 1
W = 1080

# (y at x=0, y at x=1079)
LINES = {
    2123: {
        "top_A_board_surface": (832, 832),   # first row of board surface below the entrance slit
        "top_B_incl_slit":     (820, 820),   # lower edge of the hive body: slit included
        "front_1_edge":        (992, 986),   # front edge of the board as seen from the camera
        "front_2_edge_margin": (1012, 1006), # front edge + 20 px (about half a bee length in 2123)
    },
    2125: {
        "top_A_board_surface": (776, 795),   # pre 779/794, post +4 -> union, slightly widened up
        "top_B_incl_slit":     (752, 768),   # lower edge of the red hive body
        "front_1_edge":        (1037, 1050), # pre 1029/1043, post +4..5, +3 px
        "front_2_edge_margin": (1067, 1080), # front edge + 30 px (about half a bee length in 2125)
    },
}
COL = {"top_A_board_surface": "sage", "top_B_incl_slit": "violet",     # design-system tokens (tuersteher.style)
       "front_1_edge": "paper", "front_2_edge_margin": "ink"}
SHORT = {"top_A_board_surface": "A board surface", "top_B_incl_slit": "B incl. slit",
         "front_1_edge": "1 front edge", "front_2_edge_margin": "2 edge + margin"}
PROPOSAL = ("top_B_incl_slit", "front_2_edge_margin")
OPTION_FRAME = {2123: (20, 900), 2125: (5, 900)}
PROPOSAL_FRAMES = {2123: [15, 30, 50, 70, 89], 2125: [1, 7, 13, 15, 20]}


def frame(rec, seq, k=900):
    cap = cv2.VideoCapture(str(VID / f"rec{rec}_seq{seq:03d}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    cap.release()
    return f




def line(img, rec, key, y0, thick=2):
    a, b = LINES[rec][key]
    cv2.line(img, (0, a - y0), (W - 1, b - y0), style.bgr(COL[key]), thick, cv2.LINE_AA)


def polygon(rec, top, front):
    t, f = LINES[rec][top], LINES[rec][front]
    return [[0, t[0]], [W - 1, t[1]], [W - 1, f[1]], [0, f[0]]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for rec in (2123, 2125):
        y0, y1 = VIEW[rec]
        # options figure
        seq, k = OPTION_FRAME[rec]
        img = frame(rec, seq, k)[y0:y1].copy()
        for key in LINES[rec]:
            line(img, rec, key, y0)
        img = style.caption(img, f"rec{rec} seq{seq:03d} f{k}", size=24)
        img = np.vstack([img, style.legend(img.shape[1], [(SHORT[key], COL[key]) for key in LINES[rec]], size=22, swatch="line")])
        cv2.imwrite(str(OUT / f"options_{rec}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        # proposal on 5 frames
        poly = np.array(polygon(rec, *PROPOSAL), np.int32) - [0, y0]
        tiles = []
        for s in PROPOSAL_FRAMES[rec]:
            f = frame(rec, s)[y0:y1].copy()
            shade = f.copy()
            mask = np.zeros(f.shape[:2], np.uint8)
            cv2.fillPoly(mask, [poly], 255)
            shade[mask == 0] = (shade[mask == 0] * 0.35).astype(np.uint8)
            cv2.polylines(shade, [poly], True, style.bgr("paper"), 2, cv2.LINE_AA)   # ROI = paper hairline everywhere
            tiles.append(style.caption(shade, f"rec{rec} seq{s:03d} f900", size=24))
        cv2.imwrite(str(OUT / f"proposal_{rec}.jpg"), style.grid(tiles, cols=1), [cv2.IMWRITE_JPEG_QUALITY, 90])

    cand = {"status": "draft - not approved", "date": "2026-11-05", "image_size": [1080, 1920],
            "line_format": "y at x=0, y at x=1079 (full-resolution pixels)",
            "lines": {str(r): {k: list(v) for k, v in d.items()} for r, d in LINES.items()},
            "proposal": {"top": PROPOSAL[0], "front": PROPOSAL[1],
                         "polygons": {str(r): polygon(r, *PROPOSAL) for r in LINES}}}
    (OUT / "roi_candidates.json").write_text(json.dumps(cand, indent=2))
    print("written to", OUT)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()   # --help never runs the script
    main()
