"""Phase 6 renderer v2 (demo): saved stays drawn on the video - dwell-time counter per bee, passing vs. lingering at tau.

Run:  .venv/bin/python scripts/51_render_v2.py --tracks data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s__P1 \
          --stays stays__f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0.csv --tau 12.5 --start 0 --end 20
      ... --scale 1.5          bigger output (slides)
      ... --start 25 --still --scale 2      one frame as PNG (slide still; local only, git-ignored)
      ... --full --no-bar --scale 2         the whole 9:16 frame (1080 x 1920 -> 2160 x 3840): fills the slide panel
                                            exactly and stays sharp when the clip is enlarged on the slide
      ... --hex 760 --no-bar --labels all --fill 0.35 --scale 2 --label-px 15
                                            the slide-2 demo hexagon (decision 99): box 2 : sqrt 3 (flat top, points
                                            left/right), 760 source px wide around the board; --still also writes
                                            <name>_cut.png (transparent outside the hexagon). The demo clip:
                                            --tracks data/tracks/rec2125_seq000-020/<P1> --stays <frozen 2125 tag> --tau 12
                                            --start 140 --end 160 ... --final-test
      ... --counter                         also <name>_counter.mp4: a 1000 x 1200 px paper card (5 x 6 cm on the slide),
                                            same frames and fps as the clip, so both play in sync in PowerPoint:
                                            'passiert' (sage) = stays with start and end seen, shorter than tau and longer
                                            than --min-stay-s (0.25, frozen), counted on the first frame without the bee;
                                            'verweilt' (violet) = stays that reach tau, counted on the frame the bee turns
                                            violet ('≥' stays by their lower bound; already violet at the clip start =
                                            counted from the first frame); a censored stay that ends before tau is
                                            neither; a piece that starts as a 'fragment' (continues a broken track,
                                            decision 115) is drawn but not counted again, as it is no arrival. Since the clip start; 'Aufenthalte', not bees (an ID switch splits a bee).
                                            'erkannt' (ink) = the detector's bees in this frame: detections at the operating
                                            confidence (--det-conf, default from the freeze manifest) whose centroid is on
                                            the board (ROI) and inside the visible picture (the hexagon with --hex), so it
                                            matches what the clip shows; no tracking involved
Input:  <tracks>/tracks.csv.gz + meta.json (scripts/32_track.py), <tracks>/<stays csv> (scripts/33_stays.py), the detection
        cache the tracking names (masks), data/raw/videos/rec<REC>_seq<IDX>.mp4, config/roi.json
Output: reports/share/render/<span>__<tracks name>__<stays tag>__tau<tau>_<start>-<end>s[_s<scale>][_all][_full].mp4, H.264
        (avc1; opens in Keynote/PowerPoint; mp4v if avc1 is not available, printed).
        Dataset pixels: git-ignored, stays local, never in Git/Notion (licence CC-BY-NC-4.0).

What is drawn (decision 8: "v2 with dwell times, lingering highlight, '>=' for censored stays, share counter"):
- every bee that is part of a predicted stay: its mask outline, and a dwell-time label (--labels: lingering bees only,
  or all). Slide style (src/tuersteher/style.py): sage while its stay is shorter than
  tau (passing so far), violet and thicker once it passes tau (lingering). '≥' when the stay's start is unknown
  (already on the board at the clip start, or it came out of a crowd), because then the time is a lower bound.
- labels in IBM Plex Sans (Pillow) when it is installed, else OpenCV's Hershey font with '>=' (no '≥' there).
- top bar (German, --no-bar leaves it out): clip time, tau, bees on the board now, of them lingering now, and the completed stays so far (start and end
  both seen, counted from the clip start) with how many lasted longer than tau. No percentage: long stays mostly end in
  a crowd (censored) and never complete, so a naive share would be far below the Kaplan-Meier share (review 23.11.).
- which detection belongs to a stay in a frame: among the stay's tracks with a row in that frame, the one nearest to the
  stay's own path (a track id can also own runs of other stays); a detection is drawn for one stay only.
- --full: the whole frame instead of the board strip (rows 700-1100 / 680-1120), so the clip has the slide panel's 9:16.
- ROI v1 as a dashed line. Nothing is computed from pixels: re-rendering never re-runs a model (renderer rule, AGENTS.md).

Why: the renderer is the interpretability tool (lecture S.48): it shows what "lingering" means in our measurement and
where the tracker cuts a stay (a bee whose counter restarts = a new stay piece).
Use val or train clips before the freeze; test clips only after the one-time test.
"""
import argparse
import bisect
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ_FRAMES = 1800
STRIP = {2123: (700, 1100), 2125: (680, 1120)}
from tuersteher import style  # noqa: E402  (colours of the slides, one source)
PASS, LINGER, PAPER, BAR_BG, BAR_TXT = (style.bgr(style.PASS), style.bgr(style.LINGER), style.bgr(style.PAPER),
                                        style.bgr(style.PAPER_2), style.bgr(style.INK))

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tracks", type=Path, required=True, help="output folder of scripts/32_track.py")
ap.add_argument("--stays", required=True, help="stays CSV file name inside --tracks (scripts/33_stays.py)")
ap.add_argument("--tau", type=float, required=True, help="lingering threshold in s (the frozen tau)")
ap.add_argument("--start", type=float, default=0, help="start, seconds into the clip (default 0)")
ap.add_argument("--end", type=float, help="end, seconds into the clip (default: start + 20)")
ap.add_argument("--scale", type=float, default=1.0, help="output scale (default 1.0 = 1080 px wide)")
ap.add_argument("--labels", choices=["lingering", "all"], default="lingering", help="dwell-time labels on lingering bees "
                "only (default; ~80 bees on the board crowd the picture) or on every bee")
ap.add_argument("--still", action="store_true", help="write only the frame at --start as a PNG (slide still)")
ap.add_argument("--full", action="store_true", help="the whole 9:16 frame instead of the board strip (slide panel)")
ap.add_argument("--no-bar", action="store_true", help="leave out the top bar (the slide says tau and the counts)")
ap.add_argument("--label-px", type=float, default=16, help="dwell-time label height in px at scale 1 (default 16; with --full "
                "the panel shows 1080 px on 10.7 cm, so use ~24 when the clip is not enlarged on the slide)")
ap.add_argument("--hex", type=int, metavar="WIDTH", help="cut to the slide-2 demo hexagon's box (regular, flat top, points "
                "left/right; width : height = 2 : sqrt 3) that is WIDTH source px wide (1080 = whole board width, smaller = "
                "zoomed in); centred on --hex-at. PowerPoint's hexagon clips the corners, so the board stays in the middle")
ap.add_argument("--hex-at", type=float, nargs=2, metavar=("X", "Y"), help="centre of the --hex box in source px "
                "(default: middle of the board, the ROI's bounding box)")
ap.add_argument("--fill", type=float, default=0.0, help="opacity of a mask fill in the stay colour (0 = outline only, "
                "default; ~0.35 makes sage vs. violet readable on dark bees)")
ap.add_argument("--shape", choices=["mask", "box"], default="mask", help="draw the mask outline (default: what the detector "
                "outputs and what 'on the board' is measured on) or the mask's bounding box")
ap.add_argument("--counter", action="store_true", help="also write <name>_counter.mp4: a 1000 x 1200 px card (5 x 6 cm on "
                "the slide) with 'erkannt' (detector, this frame) and 'passiert' / 'verweilt' stays since the clip start; same frames and fps as the clip, so the "
                "two play in sync")
ap.add_argument("--det-conf", type=float, help="--counter: detector confidence for 'erkannt' (default: the frozen operating "
                "confidence of detector v1, reports/test/freeze/freeze_manifest.json)")
ap.add_argument("--min-stay-s", type=float, default=0.25, help="--counter: shortest stay counted as 'passiert' in s (default "
                "0.25 = the frozen rule, decision 88; shorter pieces are detector flicker)")
ap.add_argument("--final-test", action="store_true", help="allow test sequences (only after the one-time test)")
a = ap.parse_args()
if a.full and a.hex:
    sys.exit("Stopped: --full and --hex exclude each other")
if a.counter and a.still:
    sys.exit("Stopped: --counter writes a video; leave out --still")

rel = lambda p: str(p.relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)
T = a.tracks if a.tracks.is_absolute() else ROOT / a.tracks
meta = json.loads((T / "meta.json").read_text())
rec, seqs, fps = meta["rec"], meta["seqs"], meta["fps"]
blocks = json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]
if rec == 2125 or set(seqs) & set(blocks["test"]):
    if not a.final_test:
        sys.exit("Stopped: test sequences are rendered only after the one-time test (--final-test)")
    from tuersteher import testgate                         # the freeze must exist; the access is logged
    testgate.require("51_render_v2.py", f"{meta['span']} {a.start:g}-{a.end}s")
f0 = int(round(a.start * fps))
f1 = min(meta["frames"], int(round((a.end if a.end is not None else a.start + 20) * fps)))
if a.still:
    f1 = f0 + 1
if not 0 <= f0 < f1:
    sys.exit(f"Stopped: empty frame range {f0}-{f1}")
stays_path = T / a.stays
tag = stays_path.stem.replace("stays__", "")
OUT = ROOT / "reports/share/render" / (f"{meta['span']}__{T.name}__{tag}__tau{a.tau:g}_{a.start:g}-{f1 / fps:.0f}s"
                                        + (f"_s{a.scale:g}" if a.scale != 1 else "") + ("_all" if a.labels == "all" else "")
                                        + ("_full" if a.full else "") + (f"_hex{a.hex}" if a.hex else "")
                                        + (f"_at{a.hex_at[0]:g}x{a.hex_at[1]:g}" if a.hex and a.hex_at else "")
                                        + ("_box" if a.shape == "box" else "") + (f"_fill{a.fill:g}" if a.fill else "")
                                        + (".png" if a.still else ".mp4"))

import cv2  # noqa: E402
from pycocotools import mask as M  # noqa: E402

# stays -> which detection is drawn at which frame
stays, done_ends = [], []
TAU_F = int(np.floor(a.tau * fps))             # a stay is lingering from frame s + TAU_F on: (g - s + 1) / fps > tau
passed_at, lingered_at = [], []                # --counter: frame from which each stay is counted
with open(stays_path, newline="") as fh:
    for r in csv.DictReader(fh):
        s_, e_ = int(r["start_frame"]), int(r["end_frame"])
        if s_ < f1 and r["start_censored"] == "0" and r["end_censored"] == "0":   # counter: completed stays from frame 0
            done_ends.append((e_, (e_ - s_ + 1) / fps > a.tau))
        # 'verweilt': reaches tau (the frame the bee turns violet), '≥' stays by their lower bound, either end censored;
        # a stay already past tau and still on the board at the clip start counts from the first frame
        # a piece whose start is a 'fragment' (33_stays.py --frag-gap-s: it continues a broken track of a bee that is
        # still there) is no new stay, as in the share (no arrival): drawn, but never counted again
        cont = r.get("start_type") == "fragment"
        if cont:
            pass
        elif e_ >= s_ + TAU_F and e_ >= f0 and s_ + TAU_F < f1:
            lingered_at.append(max(s_ + TAU_F, f0))
        # 'passiert': start and end both seen, never reached tau, longer than the flicker rule; counted on the first
        # frame without the bee. A censored stay that ends before tau is neither (its true length is unknown)
        elif (r["start_censored"] == "0" and r["end_censored"] == "0" and e_ < s_ + TAU_F
              and (e_ - s_ + 1) / fps > a.min_stay_s and f0 <= e_ < f1 - 1):
            passed_at.append(e_ + 1)
        if e_ < f0 or s_ >= f1:
            continue
        pth = [tuple(int(v) for v in w.split(":")) for w in r.get("path", "").split(";") if w]
        stays.append(dict(id=int(r["stay_id"]), s=s_, e=e_, tracks=[int(x) for x in r["tracks"].split(";")],
                          sc=r["start_censored"] == "1", path=np.array(pth, float).reshape(-1, 3)))
done_ends.sort()
want = {t for st in stays for t in st["tracks"]}
rows = defaultdict(dict)                       # track id -> frame -> (det, cx, cy)
with gzip.open(T / "tracks.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        g, tid = int(r["frame"]), int(r["track_id"])
        if tid in want and f0 <= g < f1:
            rows[tid][g] = (int(r["det"]), float(r["cx"]), float(r["cy"]))
cand = defaultdict(list)                       # frame -> [(distance to the stay's path, stay, det, cx, cy)]
n_missing = n_frames_st = 0
for st in stays:
    P_ = st["path"]
    for g in range(max(st["s"], f0), min(st["e"], f1 - 1) + 1):
        n_frames_st += 1
        px, py = (np.interp(g, P_[:, 0], P_[:, 1]), np.interp(g, P_[:, 0], P_[:, 2])) if len(P_) else (np.nan, np.nan)
        opts = [(float(np.hypot(cx - px, cy - py)) if len(P_) else 0.0, st, det, cx, cy)
                for tid in st["tracks"] if g in rows[tid] for det, cx, cy in [rows[tid][g]]]
        if opts:
            cand[g].append(min(opts, key=lambda o: o[0]))
        else:
            n_missing += 1                     # flicker gap or a track id that is not in tracks.csv.gz (cuts, consensus)
by_frame = defaultdict(list)                   # frame -> [(stay, det, cx, cy)], each detection for one stay only
for g, opts in cand.items():
    used = set()
    for dist, st, det, cx, cy in sorted(opts, key=lambda o: o[0]):
        if det not in used:
            used.add(det); by_frame[g].append((st, det, cx, cy))
if n_frames_st and n_missing / n_frames_st > 0.15:          # flicker gaps (<= 0.25 s) are normal: ~5-10 %
    print(f"Warning: {n_missing} of {n_frames_st} stay-frames have no track row ({n_missing / n_frames_st:.0%}): flicker gaps, or "
          "the stays were made with cuts/consensus whose track ids are not in tracks.csv.gz")
y0, y1 = STRIP[rec]
_cap = cv2.VideoCapture(str(ROOT / f"data/raw/videos/rec{rec}_seq{seqs[0]:03d}.mp4"))
FH = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); _cap.release()                  # 1920 for the 9:16 clips
# source window in full-frame px: the board strip (default), the whole frame (--full) or the hexagon's box (--hex)
roi = np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(rec)]["polygon"], np.int32)
if a.hex:
    if not 100 <= a.hex <= 1080:
        sys.exit("Stopped: --hex WIDTH must be 100-1080 source px")
    cw, ch = a.hex, int(round(a.hex * 3 ** 0.5 / 2))
    hx, hy = a.hex_at if a.hex_at else ((roi[:, 0].min() + roi[:, 0].max()) / 2, (roi[:, 1].min() + roi[:, 1].max()) / 2)
    cx0, cy0 = int(round(min(max(hx - cw / 2, 0), 1080 - cw))), int(round(min(max(hy - ch / 2, 0), FH - ch)))
else:
    cx0, cy0, cw, ch = (0, 0, 1080, FH) if a.full else (0, y0, 1080, y1 - y0)
ox, oy = -cx0, y0 - cy0                        # masks are in strip coordinates: output = (x + ox, y + oy) * scale
roi_full = roi.astype(float)
roi = roi - [cx0, cy0]
det_dir = ROOT / meta["detections"]
if a.counter:                                  # 'erkannt': visible part of the board, in full-frame px
    from matplotlib.path import Path as MPath
    if a.hex:                                  # flat-top hexagon inside its box (what PowerPoint's hexagon shows)
        vis = [(cx0 + cw / 4, cy0), (cx0 + 3 * cw / 4, cy0), (cx0 + cw, cy0 + ch / 2), (cx0 + 3 * cw / 4, cy0 + ch),
               (cx0 + cw / 4, cy0 + ch), (cx0, cy0 + ch / 2)]
    else:
        vis = [(cx0, cy0), (cx0 + cw, cy0), (cx0 + cw, cy0 + ch), (cx0, cy0 + ch)]
    ON_BOARD, VISIBLE = MPath(roi_full), MPath(np.array(vis))
    if a.det_conf is None:
        man_p = ROOT / "reports/test/freeze/freeze_manifest.json"
        if not man_p.exists():
            sys.exit("Stopped: no freeze manifest; give --det-conf (the detector's operating confidence from val)")
        a.det_conf = json.loads(man_p.read_text())["detector"]["operating_conf"]


def n_detected(dets):
    """Detector count: confidence >= --det-conf, mask centroid on the board and in the visible picture."""
    xy = np.array([(q[6], q[7]) for q in dets if q[4] >= a.det_conf], float).reshape(-1, 2)
    return int((ON_BOARD.contains_points(xy) & VISIBLE.contains_points(xy)).sum()) if len(xy) else 0


Z = a.scale                                    # everything is drawn at output resolution (sharp lines and text)
lw = lambda w: max(1, int(round(w * Z)))


def dashed(img, pts, col):
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        n = max(int(np.hypot(*(q - p)) // (12 * Z)), 1)
        for k in range(0, n, 2):
            a_, b_ = p + (q - p) * k / n, p + (q - p) * min(k + 1, n) / n
            cv2.line(img, tuple(int(v) for v in a_), tuple(int(v) for v in b_), col, lw(1), cv2.LINE_AA)


FONT_FILE = style.font_path(600)
if FONT_FILE is None:
    print("Note: IBM Plex Sans not found; labels use OpenCV's Hershey font ('>=' instead of '≥')")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
_fonts = {}


def draw_labels(img, items, outline=True):
    """items: (text, (x, y) baseline-left, BGR colour, size in px at scale 1). Bee labels get a paper-coloured halo, so violet and sage text read on any background."""
    if not items:
        return img
    if FONT_FILE is None:
        for txt, org, col, px in items:
            txt = txt.replace("≥", ">=")
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, px / 30 * Z, PAPER, lw(3), cv2.LINE_AA)
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, px / 30 * Z, col, lw(1), cv2.LINE_AA)
        return img
    pim = Image.fromarray(img[:, :, ::-1]); dr = ImageDraw.Draw(pim)
    for txt, (x, y), col, px in items:
        size = max(int(round(px * Z)), 8)
        f = _fonts.get(size) or _fonts.setdefault(size, ImageFont.truetype(FONT_FILE, size))
        dr.text((x, y), txt, font=f, fill=col[::-1], anchor="ls", stroke_width=max(1, size // 9) if outline else 0,
                stroke_fill=PAPER[::-1])
    return np.ascontiguousarray(np.asarray(pim)[:, :, ::-1])


CARD_W, CARD_H = 1000, 1200                    # --counter card: 5 x 6 cm on the slide
_cards = {}


def counter_card(n_det, n_pass, n_ling):
    """Paper card: 'erkannt' (ink, bees the detector sees now), then 'passiert' (sage) and 'verweilt' (violet) stays
    since the clip start, each with its count right-aligned, and a small note."""
    key = (n_det, n_pass, n_ling)
    if key in _cards:
        return _cards[key]
    pim = Image.new("RGB", (CARD_W, CARD_H), style.rgb(style.PAPER)); dr = ImageDraw.Draw(pim)
    if FONT_FILE is None:
        sys.exit("Stopped: --counter needs IBM Plex Sans (see docs/reference/setup.md)")
    f = lambda px, w=600: ImageFont.truetype(str(style.font_path(w)), px)
    pad = 80
    rows = (("erkannt", n_det, style.INK, 270), ("passiert", n_pass, style.PASS, 600), ("verweilt", n_ling, style.LINGER, 880))
    for word, n, col, base in rows:                # base = shared baseline of word and number
        dr.text((pad, base), word, font=f(110), fill=style.rgb(col), anchor="ls")
        room = CARD_W - 2 * pad - f(110).getlength(word) - 24          # 3+ digits: the number shrinks, never overlaps
        size = 250
        while f(size).getlength(str(n)) > room and size > 110:
            size -= 10
        dr.text((CARD_W - pad, base), str(n), font=f(size), fill=style.rgb(col), anchor="rs")
    for y_ in (370, 975):                          # hairlines: 'now' above, 'since the clip start' below
        dr.line([(pad, y_), (CARD_W - pad, y_)], fill=style.rgb(style.RULE), width=3)
    notes = ("erkannt: Bienen jetzt im Bild (Detektor)",
             f"passiert, verweilt: Aufenthalte seit Clipstart, τ = {a.tau:g} s".replace(".", ","))
    nsize = 42                                     # one size for both lines, as large as the card width allows
    while max(f(nsize, 400).getlength(t) for t in notes) > CARD_W - 2 * pad and nsize > 24:
        nsize -= 1
    for t, y_ in zip(notes, (1050, 1050 + int(nsize * 1.5))):
        dr.text((pad, y_), t, font=f(nsize, 400), fill=style.rgb(style.INK_2), anchor="ls")
    card = np.ascontiguousarray(np.asarray(pim)[:, :, ::-1])
    _cards[key] = card
    return card


OUT.parent.mkdir(parents=True, exist_ok=True)
BAR = 0 if a.no_bar else 30
W, H = int(cw * a.scale) // 2 * 2, int((ch + BAR) * a.scale) // 2 * 2       # even sizes for H.264
codec = "png" if a.still else "avc1"


class StillWriter:                                     # --still: the one frame as PNG, same drawing code
    def write(self, img):
        cv2.imwrite(str(OUT), img)
        if a.hex:                                      # + the same frame cut to the hexagon, transparent outside
            cv2.imwrite(str(OUT.with_name(OUT.stem + "_cut.png")), style.hex_crop(img, None, flat=True))

    def release(self):
        pass


vw = StillWriter() if a.still else cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*codec), fps, (W, H))
if not a.still and not vw.isOpened():
    codec = "mp4v"
    vw = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*codec), fps, (W, H))
if not a.still and not vw.isOpened():
    sys.exit(f"Stopped: no video writer could be opened for {rel(OUT)}")
OUT_C = OUT.with_name(OUT.stem + "_counter.mp4")
cw_ = cv2.VideoWriter(str(OUT_C), cv2.VideoWriter_fourcc(*codec), fps, (CARD_W, CARD_H)) if a.counter else None
if a.counter and not cw_.isOpened():
    sys.exit(f"Stopped: no video writer could be opened for {rel(OUT_C)}")
passed_at.sort(); lingered_at.sort()
n_written = 0
for i, s in enumerate(seqs):
    lo, hi = max(f0 - i * SEQ_FRAMES, 0), min(f1 - i * SEQ_FRAMES, SEQ_FRAMES)
    if lo >= hi:
        continue
    cap = cv2.VideoCapture(str(ROOT / f"data/raw/videos/rec{rec}_seq{s:03d}.mp4"))
    cache = {}
    with gzip.open(det_dir / f"rec{rec}_seq{s:03d}.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if lo <= d["f"] < hi:
                cache[d["f"]] = d["dets"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    for k in range(lo, hi):
        ok, frame = cap.read()
        if not ok:
            sys.exit(f"Stopped: could not decode frame {k} of seq {s}")
        img = frame[cy0:cy0 + ch, cx0:cx0 + cw].copy()
        if img.shape[:2] != (H - int(round(BAR * Z)), W):
            img = cv2.resize(img, (W, H - int(round(BAR * Z))), interpolation=cv2.INTER_CUBIC)
        dashed(img, roi.astype(float) * Z, PAPER)
        texts, marks = [], []
        g = i * SEQ_FRAMES + k
        n_on, n_ling = 0, 0
        for st, det, cx, cy in by_frame.get(g, []):
            dwell = (g - st["s"] + 1) / fps
            ling = dwell > a.tau
            n_on += 1; n_ling += ling
            col = LINGER if ling else PASS
            m = M.decode({"size": [y1 - y0, 1080], "counts": cache[k][det][9]})
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cs = [np.round((c_.astype(np.float32) + [ox, oy] + 0.5) * Z - 0.5).astype(np.int32) for c_ in cs]
            if cs:
                marks.append((cs, col, lw(2) if ling else lw(1)))
            if ling or a.labels == "all":
                texts.append((("≥" if st["sc"] else "") + f"{dwell:.0f} s", (int((cx + ox + 6) * Z), int((cy - y0 + oy - 6) * Z)), col, a.label_px))
        if a.fill and marks:                                   # translucent fill first, outlines on top
            layer = img.copy()
            for cs, col, _ in marks:
                cv2.drawContours(layer, cs, -1, col, -1, cv2.LINE_AA)
            img = cv2.addWeighted(layer, a.fill, img, 1 - a.fill, 0)
        for cs, col, t in marks:
            if a.shape == "box":
                bx, by, bw, bh = cv2.boundingRect(np.vstack(cs))
                cv2.rectangle(img, (bx, by), (bx + bw - 1, by + bh - 1), col, t, cv2.LINE_AA)
            else:
                cv2.drawContours(img, cs, -1, col, t, cv2.LINE_AA)
        img = draw_labels(img, texts)
        done = done_ends[:bisect.bisect_left(done_ends, (g, False))]          # completed before this frame
        if BAR:
            bar = np.full((int(round(BAR * Z)), W, 3), BAR_BG, np.uint8)
            txt = (f"{g / fps:5.1f} s   τ {a.tau:g} s   auf dem Brett {n_on}   verweilen jetzt {n_ling}   "
                   f"abgeschlossene Aufenthalte {len(done)}, davon > τ {sum(x[1] for x in done)}").replace(".", ",")
            bar = draw_labels(bar, [(txt, (int(10 * Z), int(21 * Z)), BAR_TXT, 15)], outline=False) if FONT_FILE else bar
            if not FONT_FILE:
                cv2.putText(bar, txt.replace("τ", "tau"), (int(10 * Z), int(20 * Z)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * Z,
                            BAR_TXT, lw(1), cv2.LINE_AA)
            out = np.vstack([bar, img])
        else:
            out = img
        vw.write(cv2.resize(out, (W, H)) if out.shape[:2] != (H, W) else out)           # only rounding to even sizes
        if cw_:                                                # one card per clip frame: the two videos stay in sync
            cw_.write(counter_card(n_detected(cache[k]), bisect.bisect_right(passed_at, g), bisect.bisect_right(lingered_at, g)))
        n_written += 1
    cap.release()
vw.release()
print(f"Wrote {rel(OUT)} ({n_written} frames, {len(stays)} stays in range, codec {codec})")
if cw_:
    cw_.release()
    print(f"Wrote {rel(OUT_C)} ({n_written} frames, {fps:g} fps; at the end: passiert {len(passed_at)}, "
          f"verweilt {len(lingered_at)})")
