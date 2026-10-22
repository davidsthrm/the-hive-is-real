"""Phase 0 check: is this machine ready? Prints OK / MISSING for every requirement.

Run:  python scripts/00_check_env.py
"""

import importlib
import platform
import shutil
import sys

import _bootstrap  # noqa: F401

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append(("OK", name, detail or ""))
    except Exception as e:  # report, never crash
        results.append(("MISSING", name, f"{type(e).__name__}: {e}"))


def python_version():
    v = sys.version_info
    if v < (3, 10):
        raise RuntimeError(f"Python {v.major}.{v.minor} found, need >= 3.10")
    return f"{v.major}.{v.minor}.{v.micro} on {platform.platform()}"


def torch_device():
    torch = importlib.import_module("torch")
    if torch.cuda.is_available():
        return f"torch {torch.__version__}, CUDA: {torch.cuda.get_device_name(0)}"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        x = torch.ones(2, device="mps") * 2  # tiny real computation on the Apple GPU
        return f"torch {torch.__version__}, Apple GPU (MPS) works: {x.tolist()}"
    return f"torch {torch.__version__}, CPU only (no CUDA, no MPS)"


def opencv():
    cv2 = importlib.import_module("cv2")
    return f"opencv {cv2.__version__}"


def ffmpeg():
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg not on PATH (needed for torchcodec; OpenCV works without it)")
    return path


def torchcodec():
    tc = importlib.import_module("torchcodec")
    importlib.import_module("torchcodec.decoders")
    return f"torchcodec {getattr(tc, '__version__', '?')} (optional; OpenCV is the fallback)"


def hf_login():
    from huggingface_hub import whoami

    return f"logged in as {whoami()['name']}"


def dataset_access():
    from tuersteher.data import download_metadata

    p = download_metadata()
    return f"metadata.csv downloaded to {p}"


check("Python >= 3.10", python_version)
check("PyTorch + accelerator", torch_device)
check("OpenCV (video decoding)", opencv)
check("FFmpeg on PATH", ffmpeg)
check("torchcodec (optional)", torchcodec)
check("Hugging Face login", hf_login)
check("Dataset access (gate accepted)", dataset_access)

width = max(len(n) for _, n, _ in results)
for status, name, detail in results:
    print(f"[{status:7}] {name:<{width}}  {detail}")

critical = {"Python >= 3.10", "PyTorch + accelerator", "OpenCV (video decoding)", "Hugging Face login",
            "Dataset access (gate accepted)"}
failed = [n for s, n, _ in results if s != "OK" and n in critical]
print("\nREADY for Phase 0." if not failed else f"\nNot ready yet, fix: {', '.join(failed)}")
sys.exit(1 if failed else 0)
