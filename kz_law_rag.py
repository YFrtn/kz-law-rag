"""kz-law-rag: локальный поиск и ответы по законам Республики Казахстан.

Цепочка: docx/pdf/txt -> текст -> нарезка по статьям -> гибридный поиск
(BM25 по словам + EmbeddingGemma по смыслу) -> OCC-RAG-2B отвечает со ссылкой на статью.
Все работает локально на Mac (Apple Silicon).
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import subprocess
import unicodedata
import urllib.request
from dataclasses import dataclass, asdict

# ---------------------------------------------------------------- текст

def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def read_document(path: str | pathlib.Path) -> str:
    """docx/doc/rtf/html через macOS textutil, pdf через pdftotext или pypdf, txt/md как есть."""
    p = pathlib.Path(path)
    ext = p.suffix.lower()
    if ext in {".txt", ".md"}:
        return nfc(p.read_text(encoding="utf-8"))
    if ext in {".docx", ".doc", ".rtf", ".html", ".htm", ".odt"}:
        out = subprocess.run(["textutil", "-convert", "txt", "-stdout", str(p)],
                             capture_output=True, check=True)
        return nfc(out.stdout.decode("utf-8", "replace"))
    if ext == ".pdf":
        try:
            out = subprocess.run(["pdftotext", "-layout", str(p), "-"], capture_output=True, check=True)
            return nfc(out.stdout.decode("utf-8", "replace"))
        except (FileNotFoundError, subprocess.CalledProcessError):
            from pypdf import PdfReader  # pip install pypdf
            return nfc("\n".join(pg.extract_text() or "" for pg in PdfReader(str(p)).pages))
    raise ValueError(f"Неизвестный формат: {p.name}")


# ---------------------------------------------------------------- нарезка

@dataclass
class Chunk:
    doc: str          # название закона / файла
    article: str      # "53" или "" для преамбулы
    title: str        # "Статья 53. Порядок расторжения ..."
    part: int         # номер куска внутри статьи (1..)
    text: str

    @property
    def header(self) -> str:
        h = f"{self.doc}. {self.title}" if self.title else self.doc
        return h + (f" (часть {self.part})" if self.part > 1 else "")

    def as_source(self) -> str:
        return f"{self.header}\n{self.text}"


ART_RE = re.compile(r"^\s*Статья\s+(\d+(?:-\d+)?)\.\s*(.*)$")
NOISE_RE = re.compile(r"^\s*(Сноска\.|Примечание (ИЗПИ|РЦПИ)!?)")


def split_articles(text: str, doc: str, max_chars: int = 2000) -> list[Chunk]:
    """Режет закон по заголовкам «Статья N.». Длинные статьи делит по абзацам,
    каждому куску приписывает закон и заголовок статьи. Сноски об изменениях убирает."""
    lines = [l.rstrip() for l in text.splitlines()]
    articles: list[tuple[str, str, list[str]]] = []
    cur_no, cur_title, cur = "", "", []
    for line in lines:
        m = ART_RE.match(line)
        if m:
            if cur:
                articles.append((cur_no, cur_title, cur))
            cur_no, cur_title, cur = m.group(1), f"Статья {m.group(1)}. {m.group(2).strip()}", []
            continue
        if not line.strip() or NOISE_RE.match(line):
            continue
        cur.append(re.sub(r"\s+", " ", line).strip())
    if cur:
        articles.append((cur_no, cur_title, cur))

    chunks: list[Chunk] = []
    for no, title, paras in articles:
        if not no:          # преамбула/оглавление до первой статьи пропускаем
            continue
        buf, part = [], 1
        for para in paras:
            if buf and sum(len(x) + 1 for x in buf) + len(para) > max_chars:
                chunks.append(Chunk(doc, no, title, part, "\n".join(buf)))
                buf, part = [], part + 1
            buf.append(para)
        if buf:
            chunks.append(Chunk(doc, no, title, part, "\n".join(buf)))
    return chunks


def split_fixed(text: str, doc: str, size: int = 1500, overlap: int = 200) -> list[Chunk]:
    """Наивная нарезка «каждые N символов» — для сравнения в бенче."""
    t = re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t ]+", " ", text)).strip()
    return [Chunk(doc, "", "", 1, t[i:i + size]) for i in range(0, len(t), size - overlap)]


# ---------------------------------------------------------------- поиск

def _toks(s: str) -> list[str]:
    s = nfc(s).lower().replace("ё", "е")
    return [w[:6] for w in re.findall(r"[а-яәіңғүұқөһa-z0-9]+", s) if len(w) > 2]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.D = [collections.Counter(_toks(t)) for t in texts]
        self.L = [sum(c.values()) for c in self.D]
        self.avg = sum(self.L) / max(1, len(self.L))
        self.df = collections.Counter(w for c in self.D for w in c)
        self.N, self.k1, self.b = len(self.D), k1, b

    def scores(self, q: str) -> list[float]:
        qt = _toks(q)
        out = []
        for i, c in enumerate(self.D):
            s = 0.0
            for w in qt:
                f = c.get(w)
                if f:
                    idf = math.log(1 + (self.N - self.df[w] + .5) / (self.df[w] + .5))
                    s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.L[i] / self.avg))
            out.append(s)
        return out


class Embedder:
    """EmbeddingGemma через llama-server (--embedding). Векторы кэшируются на диск."""
    def __init__(self, url: str = "http://127.0.0.1:8091/v1/embeddings"):
        self.url = url

    def _post(self, inputs: list[str]) -> list[list[float]]:
        req = urllib.request.Request(self.url, json.dumps({"input": inputs}).encode(),
                                     {"Content-Type": "application/json"})
        data = json.loads(urllib.request.urlopen(req, timeout=600).read())["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]

    def embed_docs(self, chunks: list[Chunk], batch: int = 16) -> list[list[float]]:
        texts = [f"title: {c.header} | text: {c.text}"[:6000] for c in chunks]
        vecs = []
        for i in range(0, len(texts), batch):
            vecs += self._post(texts[i:i + batch])
        return [_unit(v) for v in vecs]

    def embed_query(self, q: str) -> list[float]:
        return _unit(self._post([f"task: search result | query: {q}"])[0])


def _unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, vectors=None):
        self.chunks = chunks
        self.bm25 = BM25([c.as_source() for c in chunks])
        self.embedder = embedder
        self.vectors = vectors
        if embedder is not None and vectors is None:
            self.vectors = embedder.embed_docs(chunks)

    # --- сохранение
    def save(self, path: str | pathlib.Path):
        json.dump({"chunks": [asdict(c) for c in self.chunks], "vectors": self.vectors},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path, embedder: Embedder | None = None):
        d = json.load(open(path, encoding="utf-8"))
        return cls([Chunk(**c) for c in d["chunks"]], embedder, d["vectors"])

    # --- поиск
    def search(self, q: str, k: int = 5, mode: str = "hybrid", pool: int = 50, rrf_k: int = 60) -> list[int]:
        rank_lists = []
        if mode in ("bm25", "hybrid"):
            s = self.bm25.scores(q)
            rank_lists.append(sorted(range(len(s)), key=lambda i: -s[i])[:pool])
        if mode in ("dense", "hybrid"):
            qv = self.embedder.embed_query(q)
            s = [sum(a * b for a, b in zip(qv, v)) for v in self.vectors]
            rank_lists.append(sorted(range(len(s)), key=lambda i: -s[i])[:pool])
        if len(rank_lists) == 1:
            return rank_lists[0][:k]
        fused = collections.defaultdict(float)
        for rl in rank_lists:
            for r, i in enumerate(rl):
                fused[i] += 1.0 / (rrf_k + r + 1)
        return sorted(fused, key=lambda i: -fused[i])[:k]


# ---------------------------------------------------------------- ответ

class Answerer:
    """OCC-RAG-2B через mlx-lm. Документы идут в отдельное поле `documents` шаблона."""
    def __init__(self, model_path: str):
        from mlx_lm import load
        self.model, self.tok = load(model_path)

    def ask(self, question: str, sources: list[str], max_tokens: int = 3072) -> dict:
        from mlx_lm import generate
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": question}],
            documents=[{"text": s} for s in sources],
            add_generation_prompt=True, tokenize=False)
        out = generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        raw = out.split("</think>")[-1].strip()
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            res = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            res = {}
        res.setdefault("status", None)
        res["_raw"] = raw if not m else None
        res["_prompt_tokens"] = len(self.tok.encode(prompt))
        return res
