"""Minimal environment checks. Deliberately unrelated to the book's exercises."""
import importlib
import os
import sys
import tempfile
from pathlib import Path

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((True, name, detail or ""))
    except Exception as e:  # noqa: BLE001
        results.append((False, name, f"{type(e).__name__}: {e}"))


def python_version():
    assert sys.version_info[:2] >= (3, 13), sys.version
    return sys.version.split()[0]


def numpy_check():
    import numpy as np
    assert np.__version__.startswith("2."), np.__version__
    assert float(np.linalg.norm(np.array([3.0, 4.0]))) == 5.0
    assert np.cumsum(np.sort(np.array([3, 1, 2])))[-1] == 6
    return np.__version__


def matplotlib_check():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.png"
        plt.plot([0, 1], [1, 0])
        plt.savefig(p)
        plt.close("all")
        assert p.stat().st_size > 0
    return matplotlib.__version__


def pillow_check():
    import PIL
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.png"
        Image.new("L", (4, 4), 128).save(p)
        assert Image.open(p).size == (4, 4)
    return PIL.__version__


def marimo_check():
    import marimo
    return marimo.__version__


def mount_check():
    ds = Path("/workspace/dataset")
    assert ds.is_dir(), "dataset/ missing"
    t = ds / ".write_test"
    t.write_text("ok")
    t.unlink()
    return "dataset/ writable"


for n, f in [("python>=3.13", python_version), ("numpy 2.x", numpy_check),
             ("matplotlib (Agg savefig)", matplotlib_check), ("pillow", pillow_check),
             ("marimo", marimo_check), ("dataset mount", mount_check)]:
    check(n, f)

failed = [r for r in results if not r[0]]
for ok, n, d in results:
    print(f"[{'OK' if ok else 'FAIL'}] {n}: {d}")
sys.exit(1 if failed else 0)
