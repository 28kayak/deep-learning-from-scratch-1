"""Build a Milvus Lite search index from the book Markdown made by pdf_to_md.py.

1. Splits the Markdown into chunks along the book's headings (code blocks are never
   cut), each tagged with chapter, heading path and page numbers.
2. Embeds every chunk with BAAI/bge-m3: a dense vector (meaning) and a sparse
   vector (keywords), so searches can combine both.
3. Stores everything in a Milvus Lite file, output/book.db (git-ignored).

Usage:
    python3 scripts/build_index.py --dry-run          # on the Mac: only show the chunks
    docker compose run --rm marimo python scripts/build_index.py
    docker compose run --rm marimo python scripts/build_index.py --query "活性化関数はなぜ必要?"

Embedding needs PyTorch, which has no Intel-Mac builds, so run it in the container.
The model (~2.3 GB) downloads once to .cache/huggingface/ in the project folder.
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD = ROOT / "output" / "deeplearningpython1.md"
DEFAULT_DB = ROOT / "output" / "book.db"
COLLECTION = "book"
MODEL = "BAAI/bge-m3"

# Main text of the book: chapter 1 .. appendix A. Front matter (cover, ToC) and back
# matter (references, index) would only add noise to search results.
DEFAULT_PAGES = "23-303"

MIN_CHARS, MAX_CHARS = 300, 1200   # target chunk size; one long code block may exceed it

PAGE_RE = re.compile(r"<!-- page (\d+) -->")
FORMULA_NOTE_RE = re.compile(r"\*\[数式[^\]]*\]\*")
APPENDIX_RE = re.compile(r"^(付録[A-Z]\s*\S.*|[A-Z]\.\d+\s+\S.*)$")


# --------------------------------------------------------------------------- chunking


def read_blocks(md: str, first: int, last: int) -> list[tuple[str, int]]:
    """Split into (block, page) pairs at blank lines; fenced code stays one block."""
    blocks, page, buf, in_code = [], 0, [], False

    def flush():
        if buf and first <= page <= last:
            blocks.append(("\n".join(buf).strip(), page))
        buf.clear()

    for line in md.splitlines():
        m = PAGE_RE.fullmatch(line.strip())
        if m and not in_code:
            flush()
            page = int(m.group(1))
            continue
        if line.startswith("```"):
            in_code = not in_code
        if not line.strip() and not in_code:
            flush()
        else:
            buf.append(line)
    flush()
    return [(b, p) for b, p in blocks if b]


def make_chunks(md: str, pages: str = DEFAULT_PAGES) -> list[dict]:
    first, last = (int(x) for x in pages.split("-"))
    chunks: list[dict] = []
    chapter, chapter_label, h2, h3 = "", "", "", ""
    want_title = False
    cur: list[tuple[str, int]] = []

    def path() -> str:
        return " > ".join(x for x in (chapter_label, h2, h3) if x)

    def flush():
        body = "\n\n".join(b for b, _ in cur).strip()
        if len(FORMULA_NOTE_RE.sub("", body).strip()) >= 40:   # skip formula-only scraps
            chunks.append({"text": body, "heading": path(), "chapter": chapter,
                           "page_start": cur[0][1], "page_end": cur[-1][1]})
        cur.clear()

    for block, page in read_blocks(md, first, last):
        heading = re.match(r"^(#{1,4}) (.+)$", block) if "\n" not in block else None
        appendix = APPENDIX_RE.match(block) if "\n" not in block else None

        if want_title:                       # "# 2章" is followed by its title line
            want_title = False
            if not heading and len(block) <= 30 and "\n" not in block:
                chapter_label += " " + block
                continue

        if heading and len(heading.group(1)) > 1 and not heading.group(2).startswith(f"{chapter}."):
            heading = None   # e.g. a graph label "0.00" misread as a section; keep it as text
        if heading:
            level, title = len(heading.group(1)), heading.group(2).strip()
            if cur:
                flush()
            if level == 1:
                chapter = re.match(r"\d+", title).group(0) if re.match(r"\d+章", title) else title
                chapter_label, h2, h3 = title, "", ""
                want_title = bool(re.fullmatch(r"\d+章", title))
            elif level == 2:
                h2, h3 = title, ""
            else:
                h3 = title
            continue
        if appendix:
            if cur:
                flush()
            title = appendix.group(1)
            if title.startswith("付録"):
                chapter, chapter_label, h2, h3 = title[2], title, "", ""
            else:
                h2, h3 = title, ""
            continue

        size = sum(len(b) for b, _ in cur)
        if cur and size >= MIN_CHARS and size + len(block) > MAX_CHARS:
            flush()
        cur.append((block, page))
    if cur:
        flush()
    return chunks


def embed_input(c: dict) -> str:
    # The heading path gives each chunk its context ("which chapter is this?")
    return f"{c['heading']}\n\n{c['text']}"


# --------------------------------------------------------------------------- bge-m3


class BGEM3:
    """Minimal bge-m3 encoder: dense = normalised [CLS], sparse = ReLU(linear) per token.

    Same maths as FlagEmbedding's BGEM3FlagModel, without its heavy dependency tree.
    """

    def __init__(self, model_name: str = MODEL):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(os.cpu_count() or 4)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.sparse_linear = torch.nn.Linear(self.model.config.hidden_size, 1)
        state = torch.load(hf_hub_download(model_name, "sparse_linear.pt"), map_location="cpu")
        self.sparse_linear.load_state_dict(state)
        self.skip_ids = {self.tok.cls_token_id, self.tok.eos_token_id,
                         self.tok.pad_token_id, self.tok.unk_token_id}

    def encode(self, texts: list[str], batch_size: int = 4, max_length: int = 1024,
               progress: bool = False):
        import numpy as np

        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # less padding
        dense = [None] * len(texts)
        sparse = [None] * len(texts)
        t0 = time.time()
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt")
                hidden = self.model(**enc).last_hidden_state
                d = torch.nn.functional.normalize(hidden[:, 0], dim=-1)
                w = torch.relu(self.sparse_linear(hidden)).squeeze(-1)
                for row, i in enumerate(idx):
                    dense[i] = d[row].numpy().astype(np.float32)
                    weights: dict[int, float] = {}
                    for tid, wt in zip(enc["input_ids"][row].tolist(), w[row].tolist()):
                        if tid not in self.skip_ids and wt > 0:
                            weights[tid] = max(weights.get(tid, 0.0), wt)
                    sparse[i] = weights
                if progress:
                    done = min(start + batch_size, len(order))
                    eta = (time.time() - t0) / done * (len(order) - done)
                    print(f"\rembedding {done}/{len(order)} (~{eta / 60:.0f} min left)   ",
                          end="", file=sys.stderr, flush=True)
        if progress:
            print(file=sys.stderr)
        return dense, sparse


# --------------------------------------------------------------------------- Milvus


def build(chunks: list[dict], db: Path) -> None:
    from pymilvus import DataType, MilvusClient

    model = BGEM3()
    dense, sparse = model.encode([embed_input(c) for c in chunks], progress=True)

    client = MilvusClient(str(db))
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("text", DataType.VARCHAR, max_length=65535)
    schema.add_field("heading", DataType.VARCHAR, max_length=1024)
    schema.add_field("chapter", DataType.VARCHAR, max_length=16)
    schema.add_field("page_start", DataType.INT64)
    schema.add_field("page_end", DataType.INT64)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=len(dense[0]))
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    index = client.prepare_index_params()
    index.add_index("dense", index_type="AUTOINDEX", metric_type="IP")
    index.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
    client.create_collection(COLLECTION, schema=schema, index_params=index)

    rows = [{**c, "dense": d, "sparse": s} for c, d, s in zip(chunks, dense, sparse)]
    for i in range(0, len(rows), 100):
        client.insert(COLLECTION, rows[i:i + 100])
    print(f"indexed {len(rows)} chunks into {db} (collection '{COLLECTION}')")


def search(query: str, db: Path, k: int = 5, chapter: str | None = None,
           model: BGEM3 | None = None, client=None) -> list[dict]:
    """Hybrid search (dense + sparse, merged with reciprocal rank fusion).

    Pass a loaded `model` and an open `client` to reuse them across searches (notebook).
    """
    from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

    model = model or BGEM3()
    (qd,), (qs,) = model.encode([query])
    if client is None:
        client = MilvusClient(str(db))
        client.load_collection(COLLECTION)   # a freshly opened Milvus Lite file starts "released"
    expr =f'chapter == "{chapter}"' if chapter else ""
    reqs = [AnnSearchRequest(data=[qd], anns_field="dense", param={"metric_type": "IP"},
                             limit=k * 3, expr=expr),
            AnnSearchRequest(data=[qs], anns_field="sparse", param={"metric_type": "IP"},
                             limit=k * 3, expr=expr)]
    hits = client.hybrid_search(COLLECTION, reqs, ranker=RRFRanker(60), limit=k,
                                output_fields=["text", "heading", "chapter", "page_start", "page_end"])
    return [{**h["entity"], "score": h["distance"]} for h in hits[0]]


# --------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--md", type=Path, default=DEFAULT_MD, help="book Markdown from pdf_to_md.py")
    p.add_argument("--db", type=Path, default=DEFAULT_DB, help="Milvus Lite file")
    p.add_argument("--pages", default=DEFAULT_PAGES, help=f"page range to index (default {DEFAULT_PAGES})")
    p.add_argument("--dry-run", action="store_true", help="only split and show chunks, no model")
    p.add_argument("--query", help="search the existing index instead of building it")
    p.add_argument("-k", type=int, default=5, help="results to show for --query")
    p.add_argument("--chapter", help="restrict --query to one chapter, e.g. 3 or A")
    args = p.parse_args()

    if args.query:
        for i, h in enumerate(search(args.query, args.db, args.k, args.chapter), 1):
            pages = f"p.{h['page_start']}" + (f"-{h['page_end']}" if h["page_end"] != h["page_start"] else "")
            print(f"\n[{i}] {h['heading']}  ({pages}, score {h['score']:.4f})")
            print("    " + h["text"][:300].replace("\n", "\n    ") + ("…" if len(h["text"]) > 300 else ""))
        return

    if not args.md.is_file():
        sys.exit(f"error: {args.md} not found; run scripts/pdf_to_md.py --ocr first")
    chunks = make_chunks(args.md.read_text(encoding="utf-8"), args.pages)
    sizes = [len(c["text"]) for c in chunks]
    print(f"{len(chunks)} chunks from pages {args.pages}: chars min {min(sizes)}, "
          f"median {statistics.median(sizes):.0f}, max {max(sizes)}")

    if args.dry_run:
        by_chapter: dict[str, int] = {}
        for c in chunks:
            by_chapter[c["chapter"]] = by_chapter.get(c["chapter"], 0) + 1
        print("chunks per chapter:", by_chapter)
        for c in chunks[::max(len(chunks) // 6, 1)]:
            print(f"\n--- {c['heading']} (p.{c['page_start']}-{c['page_end']}, {len(c['text'])} chars)")
            print(c["text"][:250])
        return
    build(chunks, args.db)


if __name__ == "__main__":
    main()
