import numpy as np

from llm_bayesian_reasoning.estimators.atom_estimator import Candidate


def check_top_n(top_n: int) -> None:
    """Reject a pool size below 1, before any scoring work is done."""
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}")


def top_candidates(
    scores: np.ndarray, titles: list[str], texts: list[str], top_n: int
) -> list[Candidate]:
    """
    Return the top_n distinct entities by score, best first, ties in index order.

    A title that appears again lower in the ranking (a duplicate document in the
    index) is skipped, so the pool keeps its best-scoring copy and is still filled
    with top_n distinct entities.

    Args:
        scores (np.ndarray):
            The score of every indexed document.
        titles (list[str]):
            The entity name of every indexed document.
        texts (list[str]):
            The text of every indexed document.
        top_n (int):
            The number of documents to return.

    Returns:
        list[Candidate]: The documents, with their score as retrieval score.
    """
    candidates: list[Candidate] = []
    taken: set[str] = set()
    for index in np.argsort(-scores, kind="stable"):
        if titles[index] in taken:
            continue
        taken.add(titles[index])
        candidates.append(
            Candidate(
                entity=titles[index],
                text=texts[index],
                retrieval_score=float(scores[index]),
            )
        )
        if len(candidates) == top_n:
            break
    return candidates
