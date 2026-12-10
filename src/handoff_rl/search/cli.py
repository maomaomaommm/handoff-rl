from __future__ import annotations

import argparse
from pathlib import Path

from .bm25 import BM25Retriever, INDEX_METADATA
from .corpus import load_corpus_jsonl


def add_retriever_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index-dir", type=Path, help="Load an index here or save one built from --corpus")
    parser.add_argument("--corpus", type=Path, help="Corpus JSONL for building or verifying an index")
    parser.add_argument("--backend", choices=("auto", "bm25s", "python"), default="auto")


def load_retriever(args: argparse.Namespace) -> BM25Retriever:
    if args.index_dir and (args.index_dir / INDEX_METADATA).is_file():
        return BM25Retriever.load(args.index_dir, args.corpus)
    if not args.corpus:
        raise ValueError("provide a saved --index-dir or a --corpus to build an index")
    retriever = BM25Retriever(load_corpus_jsonl(args.corpus), backend=args.backend)
    if args.index_dir:
        retriever.save(args.index_dir)
    return retriever
