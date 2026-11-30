"""Бенч: Трудовой кодекс РК (сырой .docx с adilet.zan.kz) + OCC-RAG-2B.

Сравниваются три цепочки на одних и тех же вопросах:
  A  наивная нарезка (1500 символов) + поиск по словам (BM25)
  B  нарезка по статьям + BM25
  C  нарезка по статьям + гибридный поиск (BM25 + EmbeddingGemma)
Поиск отдельно оценивается и для «только по смыслу» (dense).

Запуск: python bench_labor_code.py <labor_code.docx> <mlx_model_dir> <out.json>
Нужен llama-server с EmbeddingGemma на 127.0.0.1:8091 (--embedding --pooling mean).
"""
import json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from kz_law_rag import read_document, split_articles, split_fixed, Index, Embedder, Answerer, nfc

SRC, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
K = 5
from questions_labor_code import QUESTIONS, UNANSWERABLE

def norm(s): return nfc(str(s or "")).lower().replace("ё", "е")
def has(text, clue): return norm(clue) in norm(text)

text = read_document(SRC)
doc = "Трудовой кодекс РК"
emb = Embedder()
t0 = time.time()
idx_fixed = Index(split_fixed(text, doc), emb)
idx_art = Index(split_articles(text, doc), emb)
print(f"index: fixed={len(idx_fixed.chunks)} articles={len(idx_art.chunks)} {time.time()-t0:.0f}s", file=sys.stderr)

ALL = {"A_fixed_bm25": (idx_fixed, "bm25"), "B_articles_bm25": (idx_art, "bm25"),
       "C_articles_hybrid": (idx_art, "hybrid"), "D_articles_dense": (idx_art, "dense")}
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else list(ALL)
PIPES = {k: v for k, v in ALL.items() if k in ONLY}
RETR_ONLY = {k: v for k, v in ALL.items() if k not in PIPES}
RETR_ONLY["E_fixed_hybrid"] = (idx_fixed, "hybrid")

# --- 1. поиск: нашелся ли нужный фрагмент в top-K
retrieval = {}
for name, (idx, mode) in {**PIPES, **RETR_ONLY}.items():
    hits = []
    for q in QUESTIONS:
        ids = idx.search(q["q"], K, mode)
        hits.append(any(has(idx.chunks[i].as_source(), q["clue"]) for i in ids))
    retrieval[name] = {"hit": sum(hits), "n": len(hits), "per_q": hits}
    print(f"retrieval {name}: {sum(hits)}/{len(hits)}", file=sys.stderr)

# --- 2. ответы модели
ans = Answerer(MODEL)
rows = []
cache = {}
for name, (idx, mode) in PIPES.items():
    for q in QUESTIONS + [{"q": u, "kind": "нет"} for u in UNANSWERABLE]:
        unans = q.get("kind") == "нет"
        ids = idx.search(q["q"], K, mode)
        srcs = [idx.chunks[i].as_source() for i in ids]
        key = (q["q"], tuple(srcs))
        if key not in cache:
            t1 = time.time(); r = ans.ask(q["q"], srcs); r["_sec"] = round(time.time() - t1, 1)
            cache[key] = r
        r = cache[key]
        text_ans = norm(r.get("answer")) + " " + norm(r.get("full_answer"))
        if unans:
            ok, cite, found = r["status"] == "UNANSWERABLE", None, None
        else:
            ok = r["status"] == "ANSWERABLE" and any(norm(k) in text_ans for k in q["keys"])
            found = any(has(s, q["clue"]) for s in srcs)
            cite = any(isinstance(s, int) and 1 <= s <= len(srcs) and has(srcs[s - 1], q["clue"])
                       for s in (r.get("sources") or []))
        verdict = ("верно" if ok else
                   "нет ответа" if r["status"] == "UNANSWERABLE" else "ошибка")
        rows.append(dict(pipe=name, kind=q.get("kind", "?"), q=q["q"], ok=ok, verdict=verdict,
                         found=found, cite=cite, status=r["status"], answer=r.get("answer"),
                         sources=r.get("sources"), sec=r["_sec"], prompt_tokens=r["_prompt_tokens"]))
        print(f"{name:18} {verdict:10} found={found} | {q['q'][:50]} -> {str(r.get('answer'))[:70]}", file=sys.stderr)

json.dump({"retrieval": retrieval, "rows": rows, "k": K,
           "chunks": {"fixed": len(idx_fixed.chunks), "articles": len(idx_art.chunks)}},
          open(OUT, "w"), ensure_ascii=False, indent=1)
