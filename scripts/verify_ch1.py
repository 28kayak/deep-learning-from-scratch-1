"""Minimal ch1 environment checks. Deliberately unrelated to the book's exercises."""
import os
import sys
import tempfile
from pathlib import Path

results = []


def check(name, fn):
    try:
        results.append((True, name, fn() or ""))
    except Exception as e:  # noqa: BLE001
        results.append((False, name, f"{type(e).__name__}: {e}"))


def backend_is_agg():
    import matplotlib
    assert matplotlib.get_backend().lower() == "agg", matplotlib.get_backend()
    return "Agg (MPLBACKEND=" + os.environ.get("MPLBACKEND", "unset") + ")"


def savefig_to_output():
    import matplotlib.pyplot as plt
    p = Path("/workspace/output/_check.png")
    plt.plot([0, 1], [0, 1])
    plt.savefig(p)
    plt.close("all")
    assert p.stat().st_size > 0
    p.unlink()
    return "output/ writable, savefig OK"


def imread_generated_png():
    # Uses a PNG generated on the fly, NOT the book's image.
    from matplotlib.image import imread
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.png"
        Image.new("RGB", (4, 3), (10, 20, 30)).save(p)
        a = imread(p)
        assert a.shape == (3, 4, 3), a.shape
    return "matplotlib.image.imread OK"


def assets_folder():
    a = Path("/workspace/assets")
    assert a.is_dir(), "assets/ missing"
    pngs = sorted(x.name for x in a.glob("*.png"))
    return f"assets/ present, PNGs: {pngs or 'none yet (drop your own)'}"


for n, f in [("matplotlib backend", backend_is_agg), ("savefig to output/", savefig_to_output),
             ("imread (generated PNG)", imread_generated_png), ("assets folder", assets_folder)]:
    check(n, f)

for ok, n, d in results:
    print(f"[{'OK' if ok else 'FAIL'}] {n}: {d}")
sys.exit(1 if any(not r[0] for r in results) else 0)
