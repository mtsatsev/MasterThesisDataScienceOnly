#!/usr/bin/env python3
"""
Build the BM25 index that the bm25 retriever config loads.

    uv run python scripts/build_bm25_index.py \
        --documents llm_bayesian_reasoning/data/index_data/documents.jsonl \
        --index index/bm25

Every corpus line becomes one indexed document, duplicate titles included.
CPU only.
"""

import argparse
from pathlib import Path

from llm_bayesian_reasoning.retrievers.bm25 import BM25Retriever
from llm_bayesian_reasoning.retrievers.index_documents import read_corpus


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    titles, texts = read_corpus(arguments.documents)
    print(f"Indexing {len(titles)} documents into {arguments.index}")
    BM25Retriever.build(titles, texts, arguments.index)


if __name__ == "__main__":
    main()
