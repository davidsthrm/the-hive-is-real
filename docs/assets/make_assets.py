"""README and social-preview images in the portfolio style (light and dark).

Run:  .venv/bin/python docs/assets/make_assets.py                  # draw from km_curve.csv (no dataset needed)
      .venv/bin/python docs/assets/make_assets.py --data data      # first recompute km_curve.csv from the final stays
Out:  docs/assets/km_curve.csv, survival-{light,dark}.svg, pipeline-{light,dark}.svg, hero-{light,dark}.svg + .png
Why:  the README shows one real figure (the Kaplan-Meier curve behind the 77 %) and one hand-drawn diagram of the
      pipeline; the hero doubles as GitHub's social preview (1280 x 640 PNG). The curve follows the rules of
      scripts/50_share.py --final-test --variant C3 --tau 4.5: arrivals (observed start) longer than 0.25 s, lost or
      crowded ends censored, 2125 without the camera set-up (seq 000 frames 0-600). km_curve.csv keeps the figure
      rebuildable without the gated dataset; it holds curve points only, no positions or pixels.
      Colours and fonts are the portfolio's (paper / ink / quiet, accent amber, Geist), not the slide design system
      in design/ and src/tuersteher/style.py. PNGs are rendered by headless Chrome.
"""
import argparse
import base64
import csv
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

FPS, SEQ_FRAMES, T0, TAU = 59.94, 1800, 0.25, 4.5
STAYS = {  # final stays (P1, decision 115 typing); seq range of the whole-recording run
    2123: ("rec2123_seq015-089", "stays__f0.25_g1_d20_k2_cd40_nc0.25_h60_b15_G_o0_v0_hv0_bs_fr1_40_fp40.csv"),
    2125: ("rec2125_seq000-020", "stays__f0.25_g1_d30_k2_cd60_nc0.25_h90_b22.5_G_o0_v0_hv0_bs_fr1_40_fp40.csv"),
}
PIPE = "y26s_l12_n40_s0__bytetrack_b1s__P1"
THEME = {
    "light": dict(paper="#FAFAF7", ink="#1A1A1A", quiet="#8A8A85", accent="#E0A526"),
    "dark": dict(paper="#111111", ink="#EDEDED", quiet="#6E6E6A", accent="#E0A526"),
}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


# ------------------------------------------------------------------ data
def km_from_stays(data):
    from tuersteher import survival as sv
    rows = []
    for rec, (clip, name) in STAYS.items():
        with open(data / "tracks" / clip / PIPE / name, newline="") as fh:
            sub = []
            for r in csv.DictReader(fh):
                sf, ef = int(r["start_frame"]), int(r["end_frame"])
                if rec == 2125 and sf // SEQ_FRAMES == 0 and sf % SEQ_FRAMES < 600:
                    continue
                t = (ef - sf + 1) / FPS
                if r["start_censored"] == "1" or t <= T0:
                    continue
                sub.append((t, r["end_censored"] != "1"))
        K = sv.km([t for t, _ in sub], [e for _, e in sub])
        cens = 1 - sum(e for _, e in sub) / len(sub)
        print(f"{rec}: n = {len(sub)}, censored {cens:.0%}, S({TAU:g} s) = {sv.km_at([t for t, _ in sub], [e for _, e in sub], TAU):.3f}")
        rows.append((rec, T0, 1.0, len(sub)))
        rows += [(rec, float(u), float(s), len(sub)) for u, s in zip(K["u"], K["S"]) if u <= 60]
    with open(HERE / "km_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rec", "t_s", "S", "n"])
        w.writerows((r, f"{t:.4f}", f"{s:.5f}", n) for r, t, s, n in rows)


def load_km():
    cur = {}
    with open(HERE / "km_curve.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            cur.setdefault(int(r["rec"]), dict(t=[], S=[], n=int(r["n"])))
            cur[int(r["rec"])]["t"].append(float(r["t_s"])); cur[int(r["rec"])]["S"].append(float(r["S"]))
    return cur


def s_at(c, x):
    return [s for t, s in zip(c["t"], c["S"]) if t <= x][-1]


# ------------------------------------------------------------------ svg helpers
def font_css():
    b = lambda f: base64.b64encode((HERE / "fonts" / f).read_bytes()).decode()
    return (f"@font-face{{font-family:Geist;src:url(data:font/woff2;base64,{b('geist.woff2')}) format('woff2');font-weight:100 900}}"
            f"@font-face{{font-family:GeistMono;src:url(data:font/woff2;base64,{b('geist-mono.woff2')}) format('woff2');font-weight:100 900}}")


def svg(w, h, body, bg=None):
    rect = f'<rect width="{w}" height="{h}" fill="{bg}"/>' if bg else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f"<style>{font_css()}text{{font-family:Geist,sans-serif}}.m{{font-family:GeistMono,monospace}}</style>"
            f"{rect}{body}</svg>")


def pct(x, y, v, size, fill, weight=600):
    """A share as '77 %' in Geist Mono, the % sign smaller and close, so the mono space does not open a gap."""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" class="m" '
            f'letter-spacing="{-size * 0.03:.1f}">{v * 100:.0f}<tspan dx="{size * 0.12:.1f}" font-size="{size * 0.62:.1f}">%</tspan></text>')


def text(x, y, s, size, fill, weight=400, anchor="start", cls="", ls=0):
    c = f' class="{cls}"' if cls else ""
    l = f' letter-spacing="{ls}"' if ls else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{c}{l}>{s}</text>')


class Sketch:
    """Excalidraw-like strokes: every line drawn twice as a slightly bent, slightly offset curve."""

    def __init__(self, seed, rough=1.0):
        self.r, self.rough = random.Random(seed), rough

    def _j(self, a):
        return self.r.uniform(-a, a)

    def line(self, x1, y1, x2, y2, col, w=1.8, passes=2):
        L = max(math.hypot(x2 - x1, y2 - y1), 1e-6)
        nx, ny = -(y2 - y1) / L, (x2 - x1) / L
        out = []
        for _ in range(passes):
            e = self.rough * min(2.2, 0.6 + L / 180)
            b = self.rough * (0.8 + L * 0.012)
            o1, o2 = self._j(b), self._j(b)
            sx, sy, ex, ey = x1 + self._j(e), y1 + self._j(e), x2 + self._j(e), y2 + self._j(e)
            c1 = (x1 + (x2 - x1) * 0.35 + nx * o1, y1 + (y2 - y1) * 0.35 + ny * o1)
            c2 = (x1 + (x2 - x1) * 0.7 + nx * o2, y1 + (y2 - y1) * 0.7 + ny * o2)
            out.append(f'<path d="M{sx:.1f} {sy:.1f} C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {ex:.1f} {ey:.1f}" '
                       f'fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round"/>')
        return "".join(out)

    def poly(self, pts, col, w=1.8, close=True):
        seg = list(zip(pts, pts[1:] + (pts[:1] if close else [])))
        return "".join(self.line(*a, *b, col, w) for a, b in seg)

    def rect(self, x, y, w, h, col, sw=1.8):
        o = 3  # corners overshoot a little, as in a quick hand sketch
        return (self.line(x - o, y, x + w + o, y, col, sw) + self.line(x + w, y - o, x + w, y + h + o, col, sw)
                + self.line(x + w + o, y + h, x - o, y + h, col, sw) + self.line(x, y + h + o, x, y - o, col, sw))

    def hachure(self, cid, clip, col, gap=8, angle=-40, w=1.4, opacity=0.55):
        xs = [p[0] for p in clip]; ys = [p[1] for p in clip]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        k = math.tan(math.radians(angle))
        span = (x1 - x0) + abs(k) * 0 + (y1 - y0)
        lines = []
        d = -span
        while d < span + (x1 - x0):
            ax, bx = x0 + d, x0 + d + (y1 - y0) / abs(k)
            lines.append(self.line(ax, y1, bx, y0, col, w, passes=1))
            d += gap
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in clip)
        return (f'<clipPath id="{cid}"><polygon points="{pts}"/></clipPath>'
                f'<g clip-path="url(#{cid})" opacity="{opacity}">{"".join(lines)}</g>')

    def arrow(self, x1, y1, x2, y2, col, w=1.8, head=11):
        a = math.atan2(y2 - y1, x2 - x1)
        h = [(x2 - head * math.cos(a + s), y2 - head * math.sin(a + s)) for s in (0.45, -0.45)]
        return self.line(x1, y1, x2, y2, col, w) + "".join(self.line(x2, y2, hx, hy, col, w) for hx, hy in h)

    def curve_arrow(self, pts, col, w=1.5, head=9):
        p = " ".join(f"{x + self._j(0.8):.1f} {y + self._j(0.8):.1f}" for x, y in pts[1:])
        out = f'<path d="M{pts[0][0]:.1f} {pts[0][1]:.1f} C{p}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round"/>'
        (ax, ay), (bx, by) = pts[-2], pts[-1]
        a = math.atan2(by - ay, bx - ax)
        return out + "".join(self.line(bx, by, bx - head * math.cos(a + s), by - head * math.sin(a + s), col, w, 1) for s in (0.5, -0.5))


def hexagon(cx, cy, r):
    return [(cx + r * math.cos(math.radians(60 * k + 30)), cy + r * math.sin(math.radians(60 * k + 30))) for k in range(6)]


def ellipse_pts(cx, cy, rx, ry, rot=0, n=26):
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    return [(cx + rx * math.cos(2 * math.pi * k / n) * c - ry * math.sin(2 * math.pi * k / n) * s,
             cy + rx * math.cos(2 * math.pi * k / n) * s + ry * math.sin(2 * math.pi * k / n) * c) for k in range(n)]


def bee(sk, cx, cy, scale, ink, accent, rot=-15, cid="bee"):
    body = ellipse_pts(cx, cy, 30 * scale, 17 * scale, rot)
    out = sk.hachure(cid, body, accent, gap=6 * scale, opacity=0.8) + sk.poly(body, ink, 1.8)
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    for dx in (-12, -1, 10):  # stripes, as tall as the body is at that point
        hh = 17 * scale * math.sqrt(max(0.0, 1 - (dx / 30) ** 2)) * 0.92
        x = cx + dx * scale * c; y = cy + dx * scale * s
        out += sk.line(x + hh * s, y - hh * c, x - hh * s, y + hh * c, ink, 2.4)
    for dx, tilt, ry in ((-8, -100, 16), (4, -70, 14)):  # two wings, above the back
        wx = cx + dx * scale * c + 24 * scale * s; wy = cy + dx * scale * s - 24 * scale * c
        out += sk.poly(ellipse_pts(wx, wy, ry * scale, 8 * scale, rot + tilt, 18), ink, 1.5)
    hx, hy = cx + 37 * scale * c, cy + 37 * scale * s
    out += sk.poly(ellipse_pts(hx, hy, 8 * scale, 8 * scale, 0, 14), ink, 1.8)
    for k in (-1, 1):  # antennae
        out += sk.line(hx + 4 * scale, hy - 6 * scale, hx + (12 + 4 * k) * scale, hy - (18 - 3 * k) * scale, ink, 1.4)
    out += sk.line(cx - 30 * scale * c, cy - 30 * scale * s, cx - 37 * scale * c, cy - 37 * scale * s, ink, 1.8)  # sting
    return out


# ------------------------------------------------------------------ figures
def survival(theme, km):
    T = THEME[theme]
    W, H, L, R, TOP, B = 920, 440, 92, 250, 60, 70
    pw, ph = W - L - R, H - TOP - B
    xm = 30
    X = lambda t: L + pw * min(t, xm) / xm
    Y = lambda s: TOP + ph * (1 - s)
    o = []
    for s in (0, 0.25, 0.5, 0.75, 1):  # grid + y ticks
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(s):.1f}" y2="{Y(s):.1f}" stroke="{T["quiet"]}" stroke-opacity="0.35" stroke-width="1"/>')
        o.append(text(L - 12, Y(s) + 5, f"{int(s * 100)} %", 15, T["quiet"], anchor="end", cls="m"))
    for t in (0, 10, 20, 30):
        o.append(text(X(t), TOP + ph + 26, str(t), 15, T["quiet"], anchor="middle", cls="m"))
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="{T["quiet"]}" stroke-width="1.2"/>')
    o.append(text(L + pw / 2, H - 12, "seconds on the landing board", 16, T["quiet"], anchor="middle"))
    o.append(text(L - 70, TOP - 26, "still on the board", 16, T["quiet"]))
    # passing | lingering, split at tau
    o.append(text(X(TAU) - 10, TOP - 8, "passing", 15, T["quiet"], anchor="end"))
    o.append(text(X(TAU) + 10, TOP - 8, "lingering", 15, T["ink"], 600))
    o.append(f'<line x1="{X(TAU):.1f}" x2="{X(TAU):.1f}" y1="{TOP - 2}" y2="{Y(0):.1f}" stroke="{T["ink"]}" stroke-width="1.6" stroke-dasharray="5 5"/>')
    o.append(text(X(TAU) + 8, Y(0) - 10, "τ = 4.5 s", 15, T["ink"], cls="m"))
    for rec, col, w in ((2125, T["quiet"], 2.2), (2123, T["accent"], 3.2)):
        c = km[rec]
        d = f"M{X(c['t'][0]):.1f} {Y(c['S'][0]):.1f}"
        for t, s in zip(c["t"][1:], c["S"][1:]):
            if t > xm:
                break
            d += f" H{X(t):.1f} V{Y(s):.1f}"
        d += f" H{X(xm):.1f}"
        o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round"/>')
        ye = Y(s_at(c, xm))
        lab = "2123" if rec == 2123 else "2125, unseen setup"
        dy = 0 if rec == 2123 else -2
        o.append(text(X(xm) + 14, ye + 5 + dy, lab, 15, T["ink"] if rec == 2123 else T["quiet"], 600 if rec == 2123 else 400))
        o.append(text(X(xm) + 14, ye + 24 + dy, f"n = {c['n']:,} arrivals", 14, T["quiet"], cls="m"))
    s77 = s_at(km[2123], TAU)
    o.append(f'<circle cx="{X(TAU):.1f}" cy="{Y(s77):.1f}" r="6" fill="{T["accent"]}" stroke="{T["paper"]}" stroke-width="2"/>')
    lx, ly = X(TAU) + 78, Y(0.36)
    o.append(pct(lx, ly, s77, 40, T["ink"]))
    o.append(text(lx, ly + 26, "of arrivals stay longer than τ", 15, T["quiet"]))
    sk = Sketch(7, 0.8)
    o.append(sk.curve_arrow([(lx - 8, ly - 22), (X(TAU) + 30, ly - 30), (X(TAU) + 12, Y(s77) + 60), (X(TAU) + 5, Y(s77) + 12)],
                            T["ink"]))
    return svg(W, H, "".join(o))


def pipeline(theme):
    T = THEME[theme]
    sk = Sketch(3)
    W, H = 1200, 330
    steps = [("video", ["hive entrance,", "two recordings"]),
             ("find bees", ["YOLO26s-seg,", "one mask per bee"]),
             ("follow them", ["ByteTrack +", "stitching"]),
             ("stays", ["on the board,", "start and end"]),
             ("survival", ["Kaplan–Meier,", "τ from the data"]),
             ("share", ["longer than τ", "per recording"])]
    bw, bh, gap, x0, y0 = 156, 104, 44, 26, 40
    o = []
    for i, (title, sub) in enumerate(steps):
        x = x0 + i * (bw + gap)
        if i == len(steps) - 1:
            o.append(sk.hachure("fill", [(x, y0), (x + bw, y0), (x + bw, y0 + bh), (x, y0 + bh)], T["accent"], gap=9, opacity=0.35))
        o.append(sk.rect(x, y0, bw, bh, T["ink"]))
        o.append(text(x + bw / 2, y0 + 38, title, 21, T["ink"], 600, "middle"))
        for k, s in enumerate(sub):
            o.append(text(x + bw / 2, y0 + 64 + k * 19, s, 14.5, T["quiet"], 400, "middle"))
        if i:
            o.append(sk.arrow(x - gap + 8, y0 + bh / 2, x - 8, y0 + bh / 2, T["ink"]))
    # what makes it work: a lost bee is censored, not gone
    xs = x0 + 3 * (bw + gap) + bw / 2
    o.append(sk.curve_arrow([(xs - 120, y0 + bh + 104), (xs - 60, y0 + bh + 100), (xs - 14, y0 + bh + 60), (xs - 4, y0 + bh + 14)],
                            T["quiet"]))
    o.append(text(xs - 128, y0 + bh + 100, "bee hidden under other bees?", 16, T["ink"], 500, "end"))
    o.append(text(xs - 128, y0 + bh + 122, "censored: it stayed at least this long", 15, T["quiet"], 400, "end"))
    xa = x0 + 5 * (bw + gap) + bw / 2
    o.append(sk.curve_arrow([(xa - 30, y0 + bh + 92), (xa - 10, y0 + bh + 80), (xa - 2, y0 + bh + 50), (xa, y0 + bh + 14)], T["quiet"]))
    o.append(pct(xa - 64, y0 + bh + 118, 0.77, 32, T["ink"]))
    o.append(text(xa + 6, y0 + bh + 142, "in 2123", 15, T["quiet"], 400, "end"))
    return svg(W, H, "".join(o))


def hero(theme, km):
    T = THEME[theme]
    sk = Sketch(11, 1.1)
    W, H = 1280, 640
    o = [text(96, 128, "the-hive-is-real", 26, T["quiet"], 500, cls="m"),
         text(92, 232, "how long do bees stay", 64, T["ink"], 650, ls=-1.5),
         text(92, 308, "on the landing board?", 64, T["ink"], 650, ls=-1.5),
         text(96, 372, "all about bees, tracking and survival analysis.", 26, T["quiet"])]
    s77 = s_at(km[2123], TAU)
    o.append(pct(88, 548, s77, 132, T["accent"]))
    o.append(text(410, 492, "of arriving bees stay longer", 26, T["ink"], 500))
    o.append(text(410, 526, "than τ = 4.5 s", 26, T["ink"], 500))
    o.append(text(410, 560, f"n = {km[2123]['n']:,}, interval 75–79 %", 20, T["quiet"], cls="m"))
    # honeycomb, upper right; three cells filled
    r = 54
    dx, dy = r * math.sqrt(3), r * 1.5
    cells = [(0, 0), (1, 0), (2, 0), (0.5, 1), (1.5, 1), (2.5, 1), (1, 2), (2, 2)]
    fill = {(1, 0), (0.5, 1), (2, 2)}
    cx0, cy0 = 868, 120
    for i, (c, rr) in enumerate(cells):
        cx, cy = cx0 + c * dx, cy0 + rr * dy
        hx = hexagon(cx, cy, r - 4)
        if (c, rr) in fill:
            o.append(sk.hachure(f"h{i}", hx, T["accent"], gap=8, opacity=0.6))
        o.append(sk.poly(hx, T["accent"], 2.2))
    # landing board with one bee on it
    o.append(sk.line(820, 492, 1210, 486, T["ink"], 2.4))
    o.append(sk.line(820, 492, 800, 520, T["ink"], 2.0))
    o.append(sk.line(1210, 486, 1230, 512, T["ink"], 2.0))
    o.append(bee(sk, 1012, 452, 1.7, T["ink"], T["accent"], rot=-6))
    return svg(W, H, "".join(o), bg=T["paper"])


def to_png(svg_path, png_path, w, h):
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "p.html"
        page.write_text(f'<html><body style="margin:0">{svg_path.read_text()}</body></html>')
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                        "--force-device-scale-factor=1", f"--screenshot={png_path}", page.as_uri()],
                       check=True, capture_output=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, help="data/ folder with the final stays: recompute km_curve.csv first")
    a = ap.parse_args()
    if a.data:
        km_from_stays(a.data)
    km = load_km()
    for th in THEME:
        (HERE / f"survival-{th}.svg").write_text(survival(th, km))
        (HERE / f"pipeline-{th}.svg").write_text(pipeline(th))
        (HERE / f"hero-{th}.svg").write_text(hero(th, km))
        to_png(HERE / f"hero-{th}.svg", HERE / f"hero-{th}.png", 1280, 640)
    print("written:", ", ".join(sorted(p.name for p in HERE.glob("*-*.*"))))
