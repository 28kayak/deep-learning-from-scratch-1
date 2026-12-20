# /// script
# requires-python = ">=3.10"
# dependencies = [
#     # 2.x of both: pymupdf has no Intel-Mac wheels, pymupdf4llm 2.0 is an empty stub
#     "pymupdf4llm>=0.0.17,<2",
#     "pymupdf>=1.26,<2",
#     "pillow",
#     "ocrmac; sys_platform == 'darwin'",  # Apple Vision OCR, used by --ocr
# ]
# ///
"""Convert a PDF to a Markdown file that an AI can read easily.

Keeps headings, lists, tables and code blocks, and marks every page with
`<!-- page N -->` so you (or the AI) can cite "see page 42".

Usage (on your Mac, no install needed):
    uv run scripts/pdf_to_md.py dataset/book.pdf
    uv run scripts/pdf_to_md.py dataset/book.pdf --pages 30-55 --images
    uv run scripts/pdf_to_md.py dataset/book.pdf -o output/ch3.md
    uv run scripts/pdf_to_md.py dataset/book.pdf --ocr      # scanned PDF

--ocr ignores the PDF's own text layer and re-reads each page image with
Apple's Vision OCR (macOS only, good at Japanese). It is slow (~5 s/page), so
results are cached per page in output/.ocr_cache/ and an interrupted run
resumes where it stopped. Formulas still come out garbled; check those against
the PDF.

Output defaults to output/<pdf name>.md (git-ignored, so book text is never committed).
"""
import argparse
import io
import json
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent


def parse_pages(spec: str, page_count: int) -> list[int]:
    """'1-3,7' -> [0, 1, 2, 6] (input is 1-based, output 0-based)."""
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a or 1), int(b or page_count)
        else:
            start = end = int(part)
        if not (1 <= start <= end <= page_count):
            sys.exit(f"error: page range '{part}' is outside 1-{page_count}")
        pages.update(range(start - 1, end))
    return sorted(pages)


# --------------------------------------------------------------------------- text layer


def extract_text_layer(doc, pages, image_dir, images: bool) -> list[str]:
    import pymupdf4llm

    chunks = pymupdf4llm.to_markdown(
        doc, pages=pages, page_chunks=True, write_images=images,
        image_path=str(image_dir), image_format="png", dpi=150, show_progress=True,
    )
    texts = []
    for chunk in chunks:
        text = chunk["text"].strip()
        if images:  # make image links relative to the .md file
            text = text.replace(str(image_dir) + "/", f"{image_dir.name}/")
        texts.append(text)
    return texts


# --------------------------------------------------------------------------- OCR

HEADER_Y = 0.92  # running header + page number live above this (Vision y is bottom-up)
HEADING_RE = re.compile(r"^(\d+(?:\.\d+)+)\s*[^\d.\s]")   # "2.3 ..." / "2.3.1 ..."
EQ_NUM_RE = re.compile(r"\((\d{1,2})\.?(\d{1,2})\)$")      # "(2.2)" (OCR may drop the dot)
PY_WORD_RE = re.compile(r"\b(def|return|import|if|else|elif|for|print|np|self)\b")
CHAPTER_RE = re.compile(r"^(\d+|付録[A-Z]?)\s*章")


def ocr_page(page, dpi: int, cache: Path) -> list:
    """[(text, confidence, [x, y, w, h])], coords normalised, origin bottom-left."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from ocrmac import ocrmac
    from PIL import Image

    img = Image.open(io.BytesIO(page.get_pixmap(dpi=dpi).tobytes("png")))
    res = ocrmac.OCR(img, framework="vision", recognition_level="accurate",
                     language_preference=["ja-JP", "en-US"]).recognize()
    items = [[t, float(c), [float(v) for v in box]] for t, c, box in res]
    cache.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


def clean(s: str) -> str:
    # NFKC: half-width katakana -> full-width, full-width ASCII （）：＃ -> ()：# (fixes code)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"✕(?=\d)", "x", s)       # Vision reads the variable x1 as ✕1
    return s.replace("・・", "…").strip()


def is_code(text: str) -> bool:
    body = text.split("#", 1)[0].strip()   # comments may be Japanese
    if not body:
        return text.startswith("#")        # a lone "# comment" line (prose never starts with #)
    ascii_ratio = sum(c.isascii() for c in body) / len(body)
    return ascii_ratio >= 0.9 and bool(
        re.search(r"[=():\[\]]|^>>>|\b(import|return|else|print)\b", body))


def fix_code(t: str) -> str:
    """Repair OCR slips that are unambiguous inside Python code."""
    t = t.replace("【", "[").replace("】", "]").replace("・", ".")
    t = re.sub(r"^(?:xxx|>{2,4})\s*", ">>> ", t)               # REPL prompt
    t = re.sub(r"^(\s*(?:>>> )?)1f\s*", r"\1if ", t)           # 1f x>0 -> if x>0
    t = re.sub(r"\b(?!(?:if|elif|in|and|or|not|return|print)\b)(\w+) \(", r"\1(", t)
    return t


def merge_rows(lines: list, body_h: float) -> list:
    """Join items Vision returned separately but that sit on the same text row."""
    merged = []
    for l in lines:
        last = merged[-1] if merged else None
        if last and abs(last["top"] - l["top"]) < 0.4 * body_h:
            a, b = sorted((last, l), key=lambda r: r["x"])
            last.update(t=a["t"] + " " + b["t"], x=a["x"], w=max(a["x"] + a["w"], b["x"] + b["w"]) - a["x"],
                        h=max(a["h"], b["h"]), y=min(a["y"], b["y"]))
        else:
            merged.append(dict(l))
    return merged


def join_lines(a: str, b: str) -> str:
    # Japanese wraps without spaces; keep a space only between two ASCII words
    if a and b and a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
        return a + " " + b
    return a + b


def layout_to_markdown(items: list) -> str:
    lines = []
    for text, _conf, (x, y, w, h) in items:
        text = clean(text)
        if text and y + h < HEADER_Y:
            lines.append({"t": text, "x": x, "y": y, "w": w, "h": h, "top": y + h})
    if not lines:
        return ""
    lines.sort(key=lambda l: (-l["top"], l["x"]))
    body_h = statistics.median(l["h"] for l in lines)
    lines = merge_rows(lines, body_h)
    prose = [l for l in lines if not is_code(l["t"])] or lines
    left = min(l["x"] for l in prose)
    right = max(l["x"] + l["w"] for l in prose)

    out, para, code, prev = [], "", [], None

    def flush_para():
        nonlocal para
        if para:
            out.append(para)
        para = ""

    def flush_code():
        if not code:
            return
        cw = statistics.median(l["w"] / max(len(l["t"]), 1) for l in code)
        x0 = min(l["x"] for l in code)
        rows = []
        for l in code:
            n = round((l["x"] - x0) / cw)
            n = 4 * round(n / 4) if n >= 2 else 0   # the book indents by 4
            rows.append(" " * n + fix_code(l["t"]))
        out.append("```python\n" + "\n".join(rows) + "\n```")
        code.clear()

    def is_formula(l) -> bool:
        t = l["t"]
        japanese = re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", t)
        if EQ_NUM_RE.search(t) and not japanese:   # prose may wrap right after "式(2.2)"
            return True
        centred = l["x"] - left > 0.2 and l["x"] + l["w"] < right - 0.1
        return centred and not PY_WORD_RE.search(t) and not japanese

    formula = None   # equation number of the formula being skipped, or "" if unknown

    def flush_formula():
        nonlocal formula
        if formula is not None:
            label = f"式({formula}) " if formula else ""
            out.append(f"*[数式 {label}— OCRでは読めないため PDF を参照]*")
        formula = None

    for l in lines:
        t = l["t"]
        in_code_area = bool(code) and l["x"] >= min(c["x"] for c in code) - 0.005 \
            and l["w"] < 0.7 and code[-1]["y"] - l["top"] < 1.5 * body_h
        if (is_code(t) or in_code_area) and not is_formula(l):   # REPL output / comment lines stay inside the block
            flush_formula()
            flush_para()
            code.append(l)
            prev = None
            continue
        flush_code()
        if is_formula(l):
            flush_para()
            m = EQ_NUM_RE.search(t)
            if m:
                formula = f"{m.group(1)}.{m.group(2)}"
            elif formula is None:
                formula = ""
            prev = None
            continue
        flush_formula()
        if CHAPTER_RE.match(t) and l["h"] > 1.3 * body_h:
            flush_para()
            out.append(f"# {t}")
            prev = None
            continue
        m = HEADING_RE.match(t)
        toc_entry = re.search(r"\s\d{1,3}$", t)   # "3.2.1 シグモイド関数 45"
        if m and l["h"] > 1.15 * body_h and len(t) < 50 and not toc_entry:
            flush_para()
            out.append("#" * min(m.group(1).count(".") + 1, 4) + " " + t)
            prev = None
            continue
        new_para = (
            prev is None
            or l["x"] > prev["x"] + 0.012                   # first-line indent
            or prev["x"] + prev["w"] < right - 0.06         # previous line ended early
            or prev["y"] - l["top"] > 1.2 * body_h          # vertical gap
        )
        if new_para:
            flush_para()
            para = t
        else:
            para = join_lines(para, t)
        prev = l
    flush_para()
    flush_code()
    flush_formula()
    return "\n\n".join(out)


def extract_ocr(doc, pdf: Path, pages, dpi: int) -> list[str]:
    if sys.platform != "darwin":
        sys.exit("error: --ocr uses Apple Vision and only runs on macOS")
    cache_dir = ROOT / "output" / ".ocr_cache" / f"{pdf.stem}-{dpi}dpi"
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts, t0 = [], time.time()
    for i, pno in enumerate(pages, 1):
        items = ocr_page(doc[pno], dpi, cache_dir / f"{pno + 1:04d}.json")
        texts.append(layout_to_markdown(items))
        eta = (time.time() - t0) / i * (len(pages) - i)
        print(f"\rOCR page {pno + 1} ({i}/{len(pages)}, ~{eta / 60:.0f} min left)   ",
              end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return texts


# --------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdf", type=Path, help="input PDF")
    p.add_argument("-o", "--output", type=Path, help="output .md (default: output/<name>.md)")
    p.add_argument("--pages", help="1-based pages to convert, e.g. '1-10,15'")
    p.add_argument("--images", action="store_true",
                   help="also save figures as PNGs next to the .md and link them")
    p.add_argument("--ocr", action="store_true",
                   help="re-read page images with Apple Vision OCR (for scanned PDFs, macOS)")
    p.add_argument("--dpi", type=int, default=200, help="render resolution for --ocr (default 200)")
    args = p.parse_args()

    if not args.pdf.is_file():
        sys.exit(f"error: {args.pdf} not found")
    if args.ocr and args.images:
        sys.exit("error: --images is not supported with --ocr (a scanned page is one big image)")
    out = args.output or ROOT / "output" / f"{args.pdf.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(args.pdf)
    pages = parse_pages(args.pages, doc.page_count) if args.pages else list(range(doc.page_count))

    if args.ocr:
        texts = extract_ocr(doc, args.pdf, pages, args.dpi)
    else:
        image_dir = out.parent / f"{out.stem}_images"
        if args.images:
            image_dir.mkdir(exist_ok=True)
        texts = extract_text_layer(doc, pages, image_dir, args.images)

    title = doc.metadata.get("title") or args.pdf.stem
    method = "Apple Vision OCR" if args.ocr else "PDF text layer"
    parts = [f"# {title}\n\n<!-- source: {args.pdf.name}, {len(pages)} of {doc.page_count} pages, "
             f"{method} -->\n"]
    empty = []
    for page_no, text in zip(pages, texts):
        if not text:
            empty.append(page_no + 1)
        parts.append(f"\n<!-- page {page_no + 1} -->\n\n{text}\n")

    out.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {out} ({len(pages)} pages, {out.stat().st_size // 1024} KB)")
    if empty:
        shown = ", ".join(map(str, empty[:20])) + (" ..." if len(empty) > 20 else "")
        print(f"warning: no text found on {len(empty)} page(s): {shown}")
        if not args.ocr:
            print("  If the PDF is a scan (images of pages), try --ocr.")


if __name__ == "__main__":
    main()
