import fcntl
from pathlib import Path

from pydantic import BaseModel, ValidationError

from llm_bayesian_reasoning.estimators.atom_estimator import AtomEstimator, Candidate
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
        if not cache_path.exists():
            return
        lines = cache_path.read_text(encoding="utf-8").split("\n")[:-1]
        for line_number, line in enumerate(lines, start=1):
            try:
                score = CachedScore.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"{cache_path}: invalid score on line {line_number}"
                ) from exc
            key = (score.entity, score.text, score.atom_text, score.negated_text)
            self.scores.setdefault(key, score.probability)

    def _append(self, lines: list[str]) -> None:
        """Append lines under an exclusive lock, after removing a cut-off last line."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a+b") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            file.seek(0)
            content = file.read()
            if content and not content.endswith(b"\n"):
                file.truncate(content.rfind(b"\n") + 1)
            file.write("".join(line + "\n" for line in lines).encode("utf-8"))
            file.flush()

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
            lines = []
            for atom in missing:
                probability = new_scores[atom.name]
                self.scores[_key(atom, candidate)] = probability
                lines.append(
                    CachedScore(
                        entity=candidate.entity,
                        text=candidate.text,
                        atom_text=atom.text,
                        negated_text=atom.negated_text,
                        probability=probability,
                    ).model_dump_json()
                )
            self._append(lines)
        return {atom.name: self.scores[_key(atom, candidate)] for atom in atoms}
