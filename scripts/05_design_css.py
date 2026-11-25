"""Write design/tokens.css (CSS custom properties) from config/design_system.json.

Run:  python scripts/05_design_css.py            write design/tokens.css
      python scripts/05_design_css.py --check    exit 1 if design/tokens.css is out of date (writes nothing)
Input:  config/design_system.json (the design-system tokens)
Output: design/tokens.css, read by design/bundle.css and every design/components/*/preview.html

Why: the HTML components and slide templates need the same values as the Python visuals. Generating the CSS from
the one tokens file (via tuersteher.style.css) keeps both in step; scripts/04_check_style.py fails while it is stale.
"""
import argparse
import sys

import _bootstrap  # noqa: F401
from tuersteher import style

OUT = style.ROOT / "design/tokens.css"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check that design/tokens.css is up to date")
    a = ap.parse_args()
    css = style.css()
    if a.check:
        ok = OUT.exists() and OUT.read_text(encoding="utf-8") == css
        print("design/tokens.css is up to date" if ok else "design/tokens.css is stale: run scripts/05_design_css.py")
        sys.exit(0 if ok else 1)
    OUT.write_text(css, encoding="utf-8")
    print("wrote", OUT.relative_to(style.ROOT))


if __name__ == "__main__":
    main()
