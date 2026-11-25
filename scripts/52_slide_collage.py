"""Phase 6: the intro collage for slide 1 - one raw frame of each recording (2123 above, 2125 below), cut to the slide-1
panel and, with --pptx, put into the panel of David's PowerPoint file as its picture fill.

Run:  .venv/bin/python scripts/52_slide_collage.py --final-test                         collage PNG only
      .venv/bin/python scripts/52_slide_collage.py --final-test --pptx deck.pptx --out deck_collage.pptx
      ... --frame 2123:20:10 --frame 2125:10:12      which frame: recording:sequence:seconds (defaults below)
      .venv/bin/python scripts/52_slide_collage.py --image my_collage.png --pptx deck.pptx --out deck_collage.pptx
                                                    put a finished picture into the panel (no video read, no test gate)
Input:  data/raw/videos/rec<REC>_seq<IDX>.mp4 (1080 x 1920, 9:16); with --pptx the slide deck (slide 1, shape '!!panel')
Labels: with --pptx two small chips "Aufnahme 2123" / "Aufnahme 2125" (10 pt, ink-2 on paper) sit in the top right corner
        of each half, so slide 3's "one new recording" has a name on slide 1 (--no-labels leaves them out).
Output: reports/phase6/slides/intro_collage.png (git-ignored: dataset pixels, licence CC-BY-NC-4.0, never in Git,
        Notion, the knowledge base or a hosted artifact); with --pptx a copy of the deck with the collage in the panel
        and the panel's placeholder text removed. The deck itself stays local (it now holds dataset pixels).

What is drawn: nothing. Two raw frames, decoded with the pinned decoder, each cut to half the panel's box (the slide-1
panel is a pentagon with its point 5.5 cm into the slide; its box is read from the deck, else 16.23 x 19.05 cm), centred
on the landing-board strip of its recording (rows 700-1100 / 680-1120, as in 51_render_v2.py), full width, then stacked
2123 over 2125. The point of the pentagon hides the outer left corners of both halves, so the board stays in view.
Why: the intro shows both setups the project measures, so "only one new recording (2125)" on slide 3 has a picture.
2125 is test data (split_v1): it is read only after the freeze, through the test gate (src/tuersteher/testgate.py,
--final-test), like every other test access; the 2123 default sequence is a non-test sequence.
"""
import argparse
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STRIP = {2123: (700, 1100), 2125: (680, 1120)}              # landing-board strip, same as scripts/51_render_v2.py
DEFAULT = {2123: (20, 10.0), 2125: (10, 12.0)}             # sequence, seconds into it (2123 seq 20: train/val, not test)
PANEL_CM = (16.227, 19.05)                                 # slide-1 panel box (33.867 - 23.14 + 5.5) x slide height

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frame", action="append", default=[], help="REC:SEQ:SECONDS, e.g. 2123:20:10 (repeat for 2125)")
ap.add_argument("--pptx", type=Path, help="slide deck to put the collage into (slide 1, shape '!!panel')")
ap.add_argument("--out", type=Path, help="output deck (required with --pptx; the input is never overwritten)")
ap.add_argument("--final-test", action="store_true", help="allow test sequences (all of 2125; only after the freeze)")
ap.add_argument("--no-labels", action="store_true", help="no recording chips on the collage")
ap.add_argument("--image", type=Path, help="use this finished picture instead of cutting frames (needs --pptx); it should "
                "have the panel's ratio (about 0.85 : 1), else it is stretched")
a = ap.parse_args()
if a.pptx and not a.out:
    sys.exit("Stopped: --pptx needs --out (the input deck is never overwritten)")
if a.out and a.pptx and a.out.resolve() == a.pptx.resolve():
    sys.exit("Stopped: --out must differ from --pptx")
if a.image and not a.pptx:
    sys.exit("Stopped: --image needs --pptx and --out")

pick = {} if a.image else dict(DEFAULT)
for f in ([] if a.image else a.frame):
    rec, seq, sec = f.split(":")
    pick[int(rec)] = (int(seq), float(sec))
test_2123 = set(json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]["test"])
for rec, (seq, sec) in pick.items():
    if rec == 2125 or seq in test_2123:
        if not a.final_test:
            sys.exit(f"Stopped: rec {rec} seq {seq} is test data; it is read only after the freeze (--final-test)")
        from tuersteher import testgate
        testgate.require("52_slide_collage.py", f"rec{rec} seq{seq:03d} {sec:g}s (raw frame for the intro slide)")

import cv2  # noqa: E402

# panel box: read from the deck if given, so the picture is never stretched
box = PANEL_CM
if a.pptx:
    with zipfile.ZipFile(a.pptx) as z:
        s1 = z.read("ppt/slides/slide1.xml").decode("utf-8")
    m = re.search(r'name="!!panel".*?<a:ext cx="(\d+)" cy="(\d+)"/>', s1, re.S)
    if not m:
        sys.exit("Stopped: slide 1 has no shape named '!!panel'")
    box = (int(m.group(1)) / 360000, int(m.group(2)) / 360000)
half = box[0] / (box[1] / 2)                               # width : height of one half

parts = []
for rec in (() if a.image else (2123, 2125)):
    seq, sec = pick[rec]
    path = ROOT / f"data/raw/videos/rec{rec}_seq{seq:03d}.mp4"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Stopped: cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
    ok, frame = cap.read(); cap.release()
    if not ok:
        sys.exit(f"Stopped: no frame at {sec:g} s in {path.name}")
    H, W = frame.shape[:2]
    h = int(round(W / half))                               # full width, height from the panel's ratio
    c = sum(STRIP[rec]) // 2
    y0 = min(max(c - h // 2, 0), H - h)
    parts.append(frame[y0:y0 + h])
    print(f"rec {rec} seq {seq:03d} at {sec:g} s: rows {y0}-{y0 + h} of {H}")
if a.image:
    png = a.image
    im = cv2.imread(str(png))
    if im is None:
        sys.exit(f"Stopped: cannot read {png}")
    ratio = im.shape[1] / im.shape[0]
    if abs(ratio / (box[0] / box[1]) - 1) > 0.02:
        print(f"Warning: {png.name} has ratio {ratio:.3f}, the panel {box[0] / box[1]:.3f}: the picture will be stretched")
else:
    img = np.vstack(parts)
    OUT = ROOT / "reports/phase6/slides"; OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "intro_collage.png"
    cv2.imwrite(str(png), img)
    print(f"Wrote {png.relative_to(ROOT)} ({img.shape[1]} x {img.shape[0]} px, panel box {box[0]:.2f} x {box[1]:.2f} cm)")

if a.pptx:
    tmp = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(a.pptx) as z:
        z.extractall(tmp)
    sp = tmp / "ppt/slides/slide1.xml"; x = sp.read_text("utf-8")
    rp = tmp / "ppt/slides/_rels/slide1.xml.rels"; r = rp.read_text("utf-8")
    media = tmp / "ppt/media"; media.mkdir(exist_ok=True)
    name = "intro_collage.png"
    k = 1
    while (media / name).exists():
        k += 1; name = f"intro_collage{k}.png"
    shutil.copy(png, media / name)
    ids = [int(i) for i in re.findall(r'Id="rId(\d+)"', r)]
    rid = f"rId{max(ids + [0]) + 1}"
    r = r.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                  f'relationships/image" Target="../media/{name}"/></Relationships>')
    # the panel: its solid fill becomes the picture, stretched to its box (same ratio, so not distorted)
    m = re.search(r'(<p:sp><p:nvSpPr><p:cNvPr id="\d+" name="!!panel".*?</a:custGeom>)<a:solidFill>.*?</a:solidFill>', x, re.S)
    if not m:
        sys.exit("Stopped: the panel on slide 1 has no solid fill to replace (already filled?)")
    x = x.replace(m.group(0), m.group(1) + f'<a:blipFill rotWithShape="1"><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/>'
                  '</a:stretch></a:blipFill>', 1)
    # the panel's placeholder text goes (it described this picture)
    for blk in re.findall(r"<p:sp>(?:(?!</p:sp>).)*?Frame vom Flugbrett.*?</p:sp>", x, re.S):
        idm = re.search(r'<p:cNvPr id="(\d+)"', blk).group(1)
        if f'spid="{idm}"' in x:
            sys.exit("Stopped: the panel's placeholder text is animated; remove it by hand")
        x = x.replace(blk, "")
    # recording chips, top right of each half (positions from the panel's box, so they follow the deck)
    if not a.no_labels:
        m = re.search(r'name="!!panel".*?<a:off x="(\d+)" y="(\d+)"/><a:ext cx="(\d+)" cy="(\d+)"/>', x, re.S)
        px, py, pw, ph = (int(v) for v in m.groups())
        nid = max(int(i) for i in re.findall(r'<p:cNvPr id="(\d+)"', x)) + 1
        cw, chh, pad = int(3.0 * 360000), int(0.62 * 360000), int(0.35 * 360000)
        for k, rec in enumerate((2123, 2125)):
            cx0, cy0 = px + pw - pad - cw, py + k * ph // 2 + pad
            x = x.replace("</p:spTree>", (
                f'<p:sp><p:nvSpPr><p:cNvPr id="{nid + k}" name="!!f-rec{rec}" descr="Aufnahme {rec}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
                f'<p:spPr><a:xfrm><a:off x="{cx0}" y="{cy0}"/><a:ext cx="{cw}" cy="{chh}"/></a:xfrm>'
                '<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val 50000"/></a:avLst></a:prstGeom>'
                '<a:solidFill><a:srgbClr val="FCFCFB"><a:alpha val="90000"/></a:srgbClr></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>'
                '<p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
                '<a:p><a:pPr algn="ctr"/><a:r><a:rPr lang="de-DE" sz="1000" dirty="0"><a:solidFill><a:srgbClr val="52514E"/></a:solidFill>'
                '<a:latin typeface="IBM Plex Sans"/><a:cs typeface="IBM Plex Sans"/></a:rPr>'
                f'<a:t>Aufnahme {rec}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree>'), 1)
    ct = tmp / "[Content_Types].xml"; t = ct.read_text("utf-8")
    if 'Extension="png"' not in t:
        t = re.sub(r"(<Types[^>]*>)", r'\1<Default Extension="png" ContentType="image/png"/>', t, count=1)
        ct.write_text(t, "utf-8")
    sp.write_text(x, "utf-8"); rp.write_text(r, "utf-8")
    files = sorted((p for p in tmp.rglob("*") if p.is_file()), key=lambda p: (p.name != "[Content_Types].xml", str(p)))
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(tmp).as_posix())
    shutil.rmtree(tmp)
    print(f"Wrote {a.out} (slide 1: collage in the panel, placeholder text removed{"" if a.no_labels else ", recording chips"}). Keep it local: it holds dataset pixels.")
