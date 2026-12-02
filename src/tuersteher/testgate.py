"""One gate for every use of test data (evaluation protocol in docs/method/evaluation_plan.md; decisions 48, 69; lecture S.44).

Every script that touches test frames, test sequences or test stay answers calls `require(script, detail)` when it is run
with --final-test. The gate lets it through only after the freeze: reports/test/test_access.log must hold a FREEZE line
whose manifest sha256 matches reports/test/freeze/freeze_manifest.json (written by scripts/36g_final_test.py --freeze).
It then appends an ACCESS line, so every test access is logged, not only the ones made through 36g.
Before the freeze --final-test is refused, whatever script is used. Review 23.11.: the flag alone was opt-in protection.
"""
import hashlib
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "reports/test/test_access.log"
MANIFEST = ROOT / "reports/test/freeze/freeze_manifest.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_manifest_sha():
    """sha256 of the manifest if the last FREEZE line names exactly this manifest, else None."""
    if not (LOG.exists() and MANIFEST.exists()):
        return None
    freezes = [l for l in LOG.read_text().splitlines() if l.startswith("FREEZE\t")]
    if not freezes or "manifest sha256 " not in freezes[-1]:
        return None
    logged = freezes[-1].split("manifest sha256 ")[1].split("\t")[0].strip()
    return logged if logged == sha256(MANIFEST) else None


def require(script, detail=""):
    """Stop unless the freeze exists; then log this access (call before reading any test data)."""
    m = frozen_manifest_sha()
    if m is None:
        sys.exit(f"Stopped: {script} --final-test is allowed only after the freeze "
                 "(scripts/36g_final_test.py --freeze; reports/test/test_access.log has no valid FREEZE line)")
    with LOG.open("a") as fh:
        fh.write(f"ACCESS\t{datetime.now().isoformat(timespec='seconds')}\t{script}\t{detail}\tmanifest {m[:16]}\n")
