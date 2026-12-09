from __future__ import annotations

import fcntl
import hashlib
import heapq
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

from ..checkpoint import atomic_write
from .corpus import SearchDocument, load_corpus_jsonl, write_corpus_jsonl

Backend = Literal["auto", "bm25s", "python"]
INDEX_METADATA = "metadata.json"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be been but by for from had has have he her his i in is it its me my of on or "
    "our she so that the their them then there these they this those to too us was we were what when "
    "where which who will with would you your".split()
)


@dataclass(frozen=True)
class SearchHit(SearchDocument):
    score: float


def _bm25s() -> Any:
    try:
        import bm25s
    except ImportError as error:
        raise RuntimeError("Install handoff-rl[search] to use the bm25s backend") from error
    return bm25s


def _english_stemmer() -> Callable[[list[str]], list[str]] | None:
    try:
        from Stemmer import Stemmer
    except ImportError:
        return None
    return Stemmer("english").stemWords


class BM25Retriever:
    def __init__(self, documents: Iterable[SearchDocument], backend: Backend = "auto") -> None:
        if backend not in ("auto", "bm25s", "python"):
            raise ValueError(f"unknown BM25 backend {backend!r}")
        native = None
        if backend != "python":
            try:
                native = _bm25s()
            except RuntimeError:
                if backend == "bm25s":
                    raise

        self._set_corpus(documents)
        self.backend = "bm25s" if native is not None else "python"
        self._stem = _english_stemmer() if native is not None else None
        self._native: Any = None
        if native is None:
            self._postings = self._build_python_index()
        else:
            tokens = [self._tokenize(f"{doc.title}\n{doc.text}") for doc in self._documents]
            if any(tokens):
                self._native = native.BM25(method="lucene")
                self._native.index(tokens, show_progress=False)

    def _set_corpus(self, documents: Iterable[SearchDocument]) -> None:
        self._documents = tuple(documents)
        digest = hashlib.sha256()
        for doc in self._documents:
            row = json.dumps((doc.doc_id, doc.title, doc.text), ensure_ascii=False)
            digest.update((row + "\n").encode("utf-8"))
        self._corpus_sha256 = digest.hexdigest()

    @property
    def settings(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "stemming": self._stem is not None,
            "corpus_sha256": self._corpus_sha256,
        }

    def _tokenize(self, text: str) -> list[str]:
        tokens = [token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS]
        return self._stem(tokens) if self._stem is not None else tokens

    def _build_python_index(self) -> dict[str, list[tuple[int, float]]]:
        counts = [Counter(self._tokenize(f"{doc.title}\n{doc.text}")) for doc in self._documents]
        lengths = [sum(count.values()) for count in counts]
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        if not any(lengths):
            return postings
        avg_length = sum(lengths) / len(lengths)
        frequencies = Counter(token for count in counts for token in count)
        k1, b = 1.2, 0.75
        idf = {
            token: math.log1p((len(counts) - df + 0.5) / (df + 0.5)) for token, df in frequencies.items()
        }
        for index, count in enumerate(counts):
            norm = k1 * (1 - b + b * lengths[index] / avg_length)
            for token, tf in count.items():
                score = idf[token] * tf * (k1 + 1) / (tf + norm)
                postings[token].append((index, score))
        return postings

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        tokens = self._tokenize(query)
        k = min(top_k, len(self._documents))
        if not tokens or k <= 0:
            return []
        if self.backend == "bm25s":
            if self._native is None:
                return []
            vocab_dict = getattr(self._native, "vocab_dict", None)
            if vocab_dict is not None and not any(token in vocab_dict for token in tokens):
                return []
            ids, scores = self._native.retrieve([tokens], k=k, show_progress=False)
            return [
                self._hit(int(index), float(score)) for index, score in zip(ids[0], scores[0]) if score > 0
            ]
        totals: dict[int, float] = defaultdict(float)
        for token in tokens:
            for index, score in self._postings.get(token, ()):
                totals[index] += score
        best = heapq.nsmallest(k, totals, key=lambda index: (-totals[index], index))
        return [self._hit(index, totals[index]) for index in best]

    def _hit(self, index: int, score: float) -> SearchHit:
        doc = self._documents[index]
        return SearchHit(doc.doc_id, doc.title, doc.text, score)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        metadata = index_dir / INDEX_METADATA
        settings = {"schema_version": 1, **self.settings, "has_native_index": self._native is not None}
        with (index_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if metadata.exists():
                if json.loads(metadata.read_text(encoding="utf-8")) != settings:
                    raise ValueError(f"{index_dir}: index settings changed; use a new index directory")
                return
            write_corpus_jsonl(index_dir / "corpus.jsonl", self._documents)
            if self._native is not None:
                self._native.save(str(index_dir / "bm25s"))
            atomic_write(metadata, json.dumps(settings, indent=2) + "\n")

    @classmethod
    def load(cls, index_dir: Path, corpus_path: Path | None = None) -> BM25Retriever:
        settings = json.loads((index_dir / INDEX_METADATA).read_text(encoding="utf-8"))
        backend = settings["backend"]
        if settings["schema_version"] != 1 or backend not in ("python", "bm25s"):
            raise ValueError(f"{index_dir}: unsupported search index format")
        documents = load_corpus_jsonl(corpus_path or index_dir / "corpus.jsonl")
        if backend == "python":
            retriever = cls(documents, backend="python")
        else:
            native = _bm25s()
            retriever = cls.__new__(cls)
            retriever._set_corpus(documents)
            retriever.backend = backend
            retriever._stem = _english_stemmer() if settings["stemming"] else None
            if settings["stemming"] and retriever._stem is None:
                raise RuntimeError("Install PyStemmer to load this English-stemmed index")
            retriever._native = (
                native.BM25.load(str(index_dir / "bm25s"), mmap=True) if settings["has_native_index"] else None
            )
        if retriever._corpus_sha256 != settings["corpus_sha256"]:
            raise ValueError(f"{index_dir}: corpus does not match the saved index")
        return retriever


def format_hits(hits: Sequence[SearchHit], max_chars_per_hit: int = 1200) -> str:
    if not hits:
        return "No matching documents found."
    return "\n\n".join(
        f"[Result {index}] Title: {hit.title}\n{hit.text[:max_chars_per_hit].strip()}"
        for index, hit in enumerate(hits, 1)
    )
