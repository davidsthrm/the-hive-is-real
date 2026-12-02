"""Public release: the presented slide deck as a PDF without dataset pixels.

Run:  .venv/bin/python scripts/61_public_slides.py                       frame-free deck + PDF (PDF via PowerPoint)
      .venv/bin/python scripts/61_public_slides.py --no-pdf              frame-free deck only (export the PDF by hand)
      ... --pptx "Claude outputs/türsteher_bienen_final.pptx"            which deck (default: the deck presented 01.12.)
      ... --frames image1.png image2.png                                 which media files hold dataset pixels
Input:  the local slide deck (git-ignored: it holds frames and the demo video, licence CC-BY-NC-4.0, gated).
Output: private/public_release/slides_public.pptx (local: it still carries the demo video file, which a PDF never shows)
        docs/slides/die_tuersteher_folien.pdf (in Git: no dataset pixels).

What changes: every picture that shows dataset pixels (slide 1: four bee close-ups and the two-recording collage;
slide 2: the poster frame of the demo video) is replaced by a placeholder of the same pixel size, so crops and shape
fills stay as they were: paper-2 ground with a note naming the dataset. Charts, text, the counter card and the
logo are unchanged. Which media files are frames was checked by eye on 02.12.2026 (decision 116); a new deck needs
the same check, so --frames has no automatic guess.
Why: the repository is public, the dataset is gated and its pixels never go into Git (README § Licence and data).
The slides are German, so the placeholder is German too.
"""
import argparse
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher import style  # noqa: E402

FRAMES = ["image1.png", "image2.png", "image4.png", "image5.png", "image6.png"]   # checked by eye, 02.12.2026
NOTE = ["Videobild nicht enthalten", "Daten: thehiveisreal (Schutera 2026)"]


def visible_x(root: Path) -> dict[str, tuple[float, float]]:
    """Per media file: the horizontal part (fractions 0-1) of its picture that lies on the slide. Pictures that run
    off the slide edge (the demo video on slide 2) get their note centred in the visible part."""
    slide_w = int(re.search(r'<p:sldSz cx="(\d+)"', (root / "ppt/presentation.xml").read_text(encoding="utf-8")).group(1))
    out = {}
    for xml in sorted((root / "ppt/slides").glob("slide*.xml")):
        rels = (xml.parent / "_rels" / (xml.name + ".rels")).read_text(encoding="utf-8")
        rid = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="\.\./media/([^"]+)"', rels))
        for pic in re.findall(r"<p:pic>.*?</p:pic>", xml.read_text(encoding="utf-8"), re.S):
            off, ext = re.search(r'<a:off x="(-?\d+)"', pic), re.search(r'<a:ext cx="(\d+)"', pic)
            if not (off and ext):
                continue
            x, cx = int(off.group(1)), int(ext.group(1))
            lo, hi = max(0, -x) / cx, min(cx, slide_w - x) / cx
            for r in re.findall(r'r:embed="(rId\d+)"', pic):
                if r in rid:
                    out[rid[r]] = (lo, hi)
    return out


def placeholder(size: tuple[int, int], span: tuple[float, float] = (0.0, 1.0)) -> Image.Image:
    w, h = size
    img = np.full((h, w, 3), style.bgr("paper-2"), np.uint8)
    x0, x1 = int(span[0] * w), int(span[1] * w)                    # visible part of the picture
    px = max(12, int(min(x1 - x0, h * 1.6) / 22))                  # text scales with the visible picture
    lines = [(NOTE[0], px, 600, "ink-2"), (NOTE[1], int(px * 0.75), 400, "muted")]
    total = sum(int(s * 1.5) for _, s, _, _ in lines)
    y = (h - total) // 2
    for s, size_px, weight, colour in lines:
        x = x0 + (x1 - x0 - style.text_width(s, size_px, weight)) // 2
        style.text(img, s, (x, y), size_px, colour, weight)
        y += int(size_px * 1.5)
    return Image.fromarray(img[:, :, ::-1])


def build(src: Path, dst: Path, frames: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        media = tmp / "ppt/media"
        spans = visible_x(tmp)
        for name in frames:
            f = media / name
            if not f.exists():
                raise SystemExit(f"not in the deck: ppt/media/{name}")
            span = spans.get(name, (0.0, 1.0))
            placeholder(Image.open(f).size, span).save(f)
            print("replaced", name, "visible x %.2f-%.2f" % span)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():                           # same order, [Content_Types].xml first
                zout.write(tmp / info.filename, info.filename)


def export_pdf(pptx: Path, pdf: Path) -> None:
    pdf.parent.mkdir(parents=True, exist_ok=True)
    script = f'''
tell application "Microsoft PowerPoint"
    open POSIX file "{pptx}"
    save active presentation in POSIX file "{pdf}" as save as PDF
    close active presentation saving no
end tell'''
    subprocess.run(["osascript", "-e", script], check=True)


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--pptx", default="Claude outputs/türsteher_bienen_final.pptx", help="the presented deck (local)")
ap.add_argument("--frames", nargs="+", default=FRAMES, help="media files in ppt/media/ that hold dataset pixels")
ap.add_argument("--out", default="private/public_release/slides_public.pptx", help="frame-free deck (local)")
ap.add_argument("--pdf", default="docs/slides/die_tuersteher_folien.pdf", help="public PDF")
ap.add_argument("--no-pdf", action="store_true", help="skip the PowerPoint export")
a = ap.parse_args()

out = (ROOT / a.out).resolve()
build((ROOT / a.pptx).resolve(), out, a.frames)
print("deck:", out.relative_to(ROOT))
if not a.no_pdf:
    export_pdf(out, (ROOT / a.pdf).resolve())
    print("pdf:", a.pdf)
