"""Check that every visual uses the design system: no hard-coded colours or fonts outside tuersteher.style.

Run:  python scripts/04_check_style.py            exit 0 = clean, exit 1 = findings (file:line and what to use instead)
Input:  scripts/*.py, src/tuersteher/*.py (except style.py), notebooks/*.ipynb (code cells), design/tokens.css
Output: a list on the terminal; writes nothing.

Why: colours, fonts and sizes live in one place (config/design_system.json, read by src/tuersteher/style.py,
decisions 64-67; rules in design/README.md), so charts, overlays, the renderer and the slides cannot drift apart. A hex code or an RGB tuple in a
script is a second source of truth. Run it before every commit that adds or changes a visual.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = [
    (re.compile(r"""["']#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?["']"""), "hex colour: use style.C[\"<token>\"]"),
    (re.compile(r"(?:color|colour|value|fill)\s*=\s*\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)"), "RGB/BGR tuple: use style.bgr(\"<token>\")"),
    (re.compile(r"cv2\.(?:polylines|line|rectangle|circle|drawContours|fillPoly|copyMakeBorder)\(.*\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)"),
     "colour tuple in a drawing call: use style.bgr(\"<token>\")"),
    (re.compile(r"cv2\.(?:putText|FONT_HERSHEY)"), "OpenCV text: use style.text / style.caption (IBM Plex Sans on paper)"),
    (re.compile(r"""(?:fontfamily|font\.family|family)\s*[=:]\s*["'](?!IBM Plex)"""), "font name: style.use() sets IBM Plex Sans"),
    (re.compile(r"plt\.rcParams\.update|matplotlib\.rcParams\.update|plt\.style\.use"), "own matplotlib style: call style.use(\"report\" | \"slide\")"),
]
DRAWS = re.compile(r"savefig|plt\.|cv2\.(?:polylines|rectangle|drawContours|putText)|ImageDraw")
# scripts that draw only internal masks for computation, never a picture for people
MASK_ONLY = {"14_lingering_windows.py", "22_eval_masks.py", "23_baseline.py"}


def code_of(p: Path) -> list[tuple[int, str]]:
    if p.suffix == ".ipynb":
        lines = []
        for c in json.loads(p.read_text(encoding="utf-8"))["cells"]:
            if c["cell_type"] == "code":
                lines += "".join(c["source"]).splitlines()
        return list(enumerate(lines, 1))
    return list(enumerate(p.read_text(encoding="utf-8").splitlines(), 1))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    files = sorted(ROOT.glob("scripts/*.py")) + sorted(ROOT.glob("src/tuersteher/*.py")) + sorted(ROOT.glob("notebooks/*.ipynb"))
    files = [f for f in files if f.name not in ("style.py", "04_check_style.py", "05_design_css.py")]
    found, unstyled = [], []
    for f in files:
        lines = code_of(f)
        text = "\n".join(l for _, l in lines)
        for n, line in lines:
            if line.lstrip().startswith("#"):
                continue
            for rx, hint in RULES:
                if rx.search(line):
                    found.append(f"{f.relative_to(ROOT)}:{n}: {hint}\n    {line.strip()[:110]}")
        if f.suffix == ".py" and f.name not in MASK_ONLY and DRAWS.search(text) and "tuersteher import style" not in text:
            unstyled.append(f"{f.relative_to(ROOT)}: draws a visual but does not import tuersteher.style")
    sys.path.insert(0, str(ROOT / "src"))
    from tuersteher import style
    css = ROOT / "design/tokens.css"
    if not css.exists() or css.read_text(encoding="utf-8") != style.css():
        unstyled.append("design/tokens.css: stale or missing, run scripts/05_design_css.py")
    for x in found + unstyled:
        print(x)
    print(f"{len(found) + len(unstyled)} finding(s) in {len(files)} files")
    sys.exit(1 if found or unstyled else 0)


if __name__ == "__main__":
    main()
