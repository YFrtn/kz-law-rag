"""Командная строка kz-law-rag.

  python cli.py index <папка_с_законами> --out index.json
  python cli.py ask index.json "Хочу уволиться сам, за сколько предупредить?"

Перед запуском поднимите EmbeddingGemma (поиск по смыслу):
  llama-server -m embeddinggemma-*.gguf --embedding --pooling mean --port 8091 -c 2048 -ub 2048 -b 2048
"""
import argparse, pathlib, sys, time
from kz_law_rag import read_document, split_articles, Index, Embedder, Answerer

EXTS = {".docx", ".doc", ".rtf", ".pdf", ".txt", ".md", ".html", ".htm"}


def cmd_index(a):
    files = [p for p in sorted(pathlib.Path(a.folder).rglob("*")) if p.suffix.lower() in EXTS]
    chunks = []
    for p in files:
        try:
            ch = split_articles(read_document(p), p.stem)
        except Exception as e:  # битый файл не должен ронять весь индекс
            print(f"  пропущен {p.name}: {e}", file=sys.stderr); continue
        chunks += ch
        print(f"  {p.name}: {len({c.article for c in ch})} статей, {len(ch)} кусков", file=sys.stderr)
    t = time.time()
    idx = Index(chunks, Embedder(a.embed_url))
    idx.save(a.out)
    print(f"Готово: {len(files)} файлов, {len(chunks)} кусков, {time.time()-t:.0f} c -> {a.out}")


def cmd_ask(a):
    idx = Index.load(a.index, Embedder(a.embed_url))
    ids = idx.search(a.question, a.k, a.mode)
    srcs = [idx.chunks[i] for i in ids]
    r = Answerer(a.model).ask(a.question, [c.as_source() for c in srcs])
    status = r.get("status")
    if status == "ANSWERABLE":
        print(r.get("full_answer") or r.get("answer"))
        print("\nИсточники:")
        for s in r.get("sources") or []:
            if isinstance(s, int) and 1 <= s <= len(srcs):
                print(f"  [{s}] {srcs[s-1].header}")
    elif status == "UNANSWERABLE":
        print("В найденных статьях ответа нет.")
        print(r.get("full_answer") or "")
    else:
        print("Модель не вернула JSON:\n", r.get("_raw"))
    if a.show:
        print("\nНайденные фрагменты:")
        for i, c in enumerate(srcs, 1):
            print(f"  [{i}] {c.header}")


def main():
    ap = argparse.ArgumentParser(description="Поиск и ответы по законам РК, локально")
    ap.add_argument("--embed-url", default="http://127.0.0.1:8091/v1/embeddings")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("index"); p.add_argument("folder"); p.add_argument("--out", default="index.json")
    p.set_defaults(func=cmd_index)
    p = sub.add_parser("ask"); p.add_argument("index"); p.add_argument("question")
    p.add_argument("--model", default="yfrtn/OCC-RAG-2B-MLX-8bit")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    p.add_argument("--show", action="store_true", help="показать найденные фрагменты")
    p.set_defaults(func=cmd_ask)
    a = ap.parse_args(); a.func(a)


if __name__ == "__main__":
    main()
