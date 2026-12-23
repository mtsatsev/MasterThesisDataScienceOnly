#!/usr/bin/env python3
"""
Build the E5 index that the e5 retriever config loads.

    uv run python scripts/build_e5_index.py \
        --documents llm_bayesian_reasoning/data/index_data/documents.jsonl \
        --index index/e5_rebuilt

Every corpus line becomes one indexed document, duplicate titles included.
Loads the E5 model, so run it on the server. The config's query_encoder must be
the same model.
"""

import argparse
from pathlib import Path

from llm_bayesian_reasoning.experiments.loaders import load_query_encoder
from llm_bayesian_reasoning.retrievers.e5 import E5Retriever
from llm_bayesian_reasoning.retrievers.index_documents import read_corpus


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--model", default="intfloat/e5-base-v2")
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    titles, texts = read_corpus(arguments.documents)
    print(f"Encoding {len(titles)} documents with {arguments.model}")
    encoder = load_query_encoder(arguments.model)
    E5Retriever.build(titles, texts, arguments.index, encoder)


if __name__ == "__main__":
    main()
