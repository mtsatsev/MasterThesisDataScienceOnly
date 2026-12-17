from pathlib import Path

from pydantic import BaseModel

from llm_bayesian_reasoning.estimators.atom_estimator import AtomEstimator, Candidate
from llm_bayesian_reasoning.experiments.jsonl_file import append_jsonl, read_jsonl
from llm_bayesian_reasoning.records.atoms import Atom

CacheKey = tuple[str, str, str, str]


class CachedScore(BaseModel):
    """One atom score, as one line of the cache file."""

    entity: str
    text: str
    atom_text: str
    negated_text: str
    probability: float


def _key(atom: Atom, candidate: Candidate) -> CacheKey:
    """Return what the score depends on: entity, document, atom and negation."""
    return (candidate.entity, candidate.text, atom.text, atom.negated_text)


class CachedEstimator:
    """An AtomEstimator that remembers every atom score on disk, so the same
    question is never asked twice, across queries and across runs.

    The cache file must belong to one model, estimator and settings; the key holds
    only what changes the question within it. Writes take an exclusive flock on
    the file, so runs sharing it do not corrupt each other."""

    def __init__(self, estimator: AtomEstimator, cache_path: Path):
        """
        Args:
            estimator (AtomEstimator):
                The estimator that scores atoms not cached yet.
            cache_path (Path):
                The JSON Lines cache, created on the first new score.
        """
        self.estimator = estimator
        self.cache_path = cache_path
        self.scores: dict[CacheKey, float] = {}
        for score in read_jsonl(cache_path, CachedScore, "score"):
            key = (score.entity, score.text, score.atom_text, score.negated_text)
            self.scores.setdefault(key, score.probability)

    def estimate_atoms(
        self, atoms: list[Atom], candidate: Candidate
    ) -> dict[str, float]:
        """
        Return the probability of each atom, asking the wrapped estimator only for
        the atoms not cached, in one call and in query order.

        Args:
            atoms (list[Atom]):
                The atoms of the query.
            candidate (Candidate):
                The entity and its document.

        Returns:
            dict[str, float]: The probability of each atom, keyed by its name in
                this query.
        """
        missing = [atom for atom in atoms if _key(atom, candidate) not in self.scores]
        if missing:
            new_scores = self.estimator.estimate_atoms(missing, candidate)
            new_lines = []
            for atom in missing:
                probability = new_scores[atom.name]
                self.scores[_key(atom, candidate)] = probability
                new_lines.append(
                    CachedScore(
                        entity=candidate.entity,
                        text=candidate.text,
                        atom_text=atom.text,
                        negated_text=atom.negated_text,
                        probability=probability,
                    )
                )
            append_jsonl(self.cache_path, new_lines)
        return {atom.name: self.scores[_key(atom, candidate)] for atom in atoms}
