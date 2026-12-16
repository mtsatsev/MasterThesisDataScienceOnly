#!/usr/bin/env python3
"""
Write the clean QueryRecord file of a raw parsed QUEST file.

The reviewed record repairs are always applied, but only those whose query id is
in the input file, so the same table works for the full test set and for a
subset such as the 30-query sample.

    uv run python scripts/prepare_dataset.py
    uv run python scripts/prepare_dataset.py \\
        --raw llm_bayesian_reasoning/data/preprocessed_data/parsed_test_with_negs_seed7_k30.jsonl \\
        --output llm_bayesian_reasoning/data/records/test_records_30q.jsonl
"""

import argparse
import json
from pathlib import Path

from llm_bayesian_reasoning.records.prepare import prepare_dataset
from llm_bayesian_reasoning.records.record_repairs import (
    RECORD_REPAIRS_PATH,
    load_record_repairs,
)

DATA = Path(__file__).parents[1] / "llm_bayesian_reasoning" / "data"


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument(
        "--raw",
        type=Path,
        default=DATA / "preprocessed_data" / "parsed_test_with_negs.jsonl",
        help="The raw parsed queries, one per line.",
    )
    parser.add_argument(
        "--quest",
        type=Path,
        default=DATA / "quest_data" / "test.jsonl",
        help="The QUEST file whose docs are the relevant entities.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "records" / "test_records.jsonl",
        help="The clean records file to write; replaced if it exists.",
    )
    parser.add_argument(
        "--repairs",
        type=Path,
        default=RECORD_REPAIRS_PATH,
        help="The reviewed record repair table.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    with arguments.raw.open(encoding="utf-8") as file:
        query_ids = {json.loads(line)["id"] for line in file if line.strip()}
    repairs = {
        query_id: repair
        for query_id, repair in load_record_repairs(arguments.repairs).items()
        if query_id in query_ids
    }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    prepare_dataset(arguments.raw, arguments.quest, arguments.output, repairs)
    print(
        f"Wrote {len(query_ids)} records to {arguments.output} "
        f"({len(repairs)} repaired)"
    )


if __name__ == "__main__":
    main()
