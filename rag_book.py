import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pymupdf
    from pymilvus import MilvusClient

    from scripts.build_index import BGEM3, COLLECTION, DEFAULT_DB, ROOT, search

    PDF = ROOT / "dataset" / "deeplearningpython1.pdf"
    return (
        BGEM3,
        COLLECTION,
        DEFAULT_DB,
        MilvusClient,
        PDF,
        mo,
        pymupdf,
        search,
    )


@app.cell
def _(mo):
    mo.md("""
    # 本を検索する

    `scripts/build_index.py` で作った Milvus インデックス (`output/book.db`) を、
    bge-m3 の dense(意味)+ sparse(キーワード)ハイブリッド検索で引きます。
    日本語でも英語でも質問できます。数式は OCR で読めないので、該当ページを PDF で確認してください。
    """)


@app.cell
def _(BGEM3, COLLECTION, DEFAULT_DB, MilvusClient, mo):
    with mo.status.spinner(title="bge-m3 を読み込み中…(約20秒)"):
        model = BGEM3()
        client = MilvusClient(str(DEFAULT_DB))
        client.load_collection(COLLECTION)
    _n = client.get_collection_stats(COLLECTION)["row_count"]
    mo.md(f"インデックス読み込み完了: **{_n}** チャンク")
    return client, model


@app.cell(hide_code=True)
def _(PDF, mo, pymupdf):
    _pdf = pymupdf.open(PDF) if PDF.exists() else None
    _cache = {}


    def page_image(pno: int, dpi: int = 110):
        """The printed page as an image: real formulas and figures, not OCR text."""
        if _pdf is None:
            return mo.md(f"*{PDF.name} が見つかりません*")
        if pno not in _cache:
            _cache[pno] = _pdf[pno - 1].get_pixmap(dpi=dpi).tobytes("png")
        return mo.image(_cache[pno], width=520)

    return (page_image,)


@app.cell
def _(mo):
    query = mo.ui.text(placeholder="例: 活性化関数はなぜ非線形でないといけない?", label="質問",
                       full_width=True)
    chapter = mo.ui.dropdown(
        {"全章": None, **{f"{_c}章": _c for _c in "12345678"}, "付録A": "A"},
        value="全章", label="章",
    )
    k = mo.ui.slider(1, 10, value=5, label="件数", show_value=True)
    mo.vstack([query, mo.hstack([chapter, k], justify="start", gap=2)])
    return chapter, k, query


@app.cell
def _(DEFAULT_DB, chapter, client, k, mo, model, page_image, query, search):
    mo.stop(not query.value.strip(), mo.md("*質問を入力して Enter を押すと、本の該当箇所を表示します。*"))

    _hits = search(query.value, DEFAULT_DB, k.value, chapter.value, model=model, client=client)
    _cards = []
    for _i, _h in enumerate(_hits, 1):
        _a, _b = _h["page_start"], _h["page_end"]
        _pages = f"p.{_a}" + (f"–{_b}" if _b != _a else "")
        _page_nos = list(range(_a, min(_b, _a + 2) + 1))   # at most 3 pages
        _preview = mo.accordion({
            f"📄 PDF {_pages} を表示(数式・図)": mo.hstack(
                [mo.vstack([page_image(_p), mo.md(f"<small>p.{_p}</small>")], align="center")
                 for _p in _page_nos], wrap=True, justify="start"),
        })
        _cards.append(mo.callout(mo.vstack([
            mo.md(f"**{_i}. {_h['heading']}**  \n<small>{_pages} · score {_h['score']:.4f}</small>"
                  f"\n\n{_h['text']}"),
            _preview,
        ]), kind="neutral"))
    mo.vstack(_cards) if _cards else mo.md("見つかりませんでした。")


if __name__ == "__main__":
    app.run()
