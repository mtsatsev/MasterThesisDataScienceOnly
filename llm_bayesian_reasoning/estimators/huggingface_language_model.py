import torch
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizerBase


class HuggingFaceLanguageModel:
    """The LanguageModel protocol on a Hugging Face causal language model, reusing
    the KV cache of a shared prefix."""

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase):
        """
        Args:
            model (PreTrainedModel):
                A causal language model, already placed on its device.
            tokenizer (PreTrainedTokenizerBase):
                The model's tokenizer.
        """
        self.model = model
        self.tokenizer = tokenizer

    def _device(self) -> torch.device:
        """Return the device of the model's first parameter."""
        return next(self.model.parameters()).device

    def _ids(self, text: str, add_special_tokens: bool) -> list[int]:
        """Return the token ids of a text."""
        return self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]

    def _forward(self, ids: list[int], cache: DynamicCache, last_only: bool):
        """Run the model on ids after the cache and return float32 log-probabilities."""
        logits = self.model(
            input_ids=torch.tensor([ids], device=self._device()),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1 if last_only else 0,
        ).logits[0]
        return torch.log_softmax(logits.float(), dim=-1)

    def answer_logprobs(
        self, prompts: list[str], answers: list[str]
    ) -> list[dict[str, float]]:
        """
        Return, per prompt, the log-probability of each answer text coming next.

        An answer's score is the sum of the log-probabilities of exactly its own
        tokens after the prompt; nothing after the answer is scored. A one-token
        answer is therefore that token's next-token log-probability. The prompts'
        shared token prefix is computed once, and each prompt's cache is reused for
        its answers.

        Args:
            prompts (list[str]):
                The prompts, tokenized with the model's special tokens.
            answers (list[str]):
                The answer texts, tokenized without special tokens; none may be
                empty or start another answer.

        Returns:
            list[dict[str, float]]: One dictionary per prompt, mapping each answer
                to its log-probability.
        """
        answer_ids = {}
        for answer in answers:
            ids = self._ids(answer, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Answer {answer!r} is empty")
            answer_ids[answer] = ids
        for first, first_ids in answer_ids.items():
            for second, second_ids in answer_ids.items():
                if first != second and second_ids[: len(first_ids)] == first_ids:
                    raise ValueError(
                        f"Answer {first!r} starts answer {second!r}, so their "
                        "probabilities overlap"
                    )
        if not prompts:
            return []

        prompt_ids = [self._ids(prompt, add_special_tokens=True) for prompt in prompts]
        shared = min(len(ids) for ids in prompt_ids) - 1 if len(prompts) > 1 else 0
        for ids in prompt_ids[1:]:
            shared = next(
                (
                    index
                    for index in range(shared)
                    if ids[index] != prompt_ids[0][index]
                ),
                shared,
            )

        results = []
        cache = DynamicCache()
        with torch.inference_mode():
            if shared > 0:
                self._forward(prompt_ids[0][:shared], cache, last_only=True)
            for ids in prompt_ids:
                last = self._forward(ids[shared:], cache, last_only=True)[-1]
                results.append(self._score_answers(last, cache, len(ids), answer_ids))
                cache.crop(shared)
        return results

    def _score_answers(
        self,
        first_logprobs: torch.Tensor,
        cache: DynamicCache,
        prompt_length: int,
        answer_ids: dict[str, list[int]],
    ) -> dict[str, float]:
        """
        Sum each answer's token log-probabilities after a prompt already in the
        cache, feeding every distinct shared answer prefix only once.

        The answers form a tree of token prefixes; each prefix that some answer
        continues past is fed once, and its next-token distribution scores the
        next token of every answer below it. The cache is cropped back to the
        prompt afterwards.

        Args:
            first_logprobs (torch.Tensor):
                The next-token log-probabilities at the prompt's last position.
            cache (DynamicCache):
                The cache holding exactly the prompt.
            prompt_length (int):
                The prompt's number of tokens.
            answer_ids (dict[str, list[int]]):
                The token ids of each answer.

        Returns:
            dict[str, float]: The log-probability of each answer.
        """
        scores = {
            answer: float(first_logprobs[tokens[0]])
            for answer, tokens in answer_ids.items()
        }

        def expand(path: tuple[int, ...]) -> None:
            logprobs = self._forward([path[-1]], cache, last_only=True)[-1]
            children = set()
            for answer, tokens in answer_ids.items():
                if len(tokens) > len(path) and tuple(tokens[: len(path)]) == path:
                    scores[answer] += float(logprobs[tokens[len(path)]])
                    if len(tokens) > len(path) + 1:
                        children.add(tuple(tokens[: len(path) + 1]))
            for child in sorted(children):
                expand(child)
                cache.crop(prompt_length + len(path))

        roots = {(tokens[0],) for tokens in answer_ids.values() if len(tokens) > 1}
        for root in sorted(roots):
            expand(root)
            cache.crop(prompt_length)
        return scores

    def continuation_token_logprobs(
        self, requests: list[tuple[str, str]]
    ) -> list[list[float]]:
        """
        Return, per (prefix, continuation) request, the log-probability of each
        continuation token after the prefix.

        The prefix is tokenized with the model's special tokens and the
        continuation without, separately; requests with the same prefix share
        its KV cache.

        Args:
            requests (list[tuple[str, str]]):
                The (prefix, continuation) pairs to evaluate.

        Returns:
            list[list[float]]: One list per request, one log-probability per
                continuation token.
        """
        by_prefix: dict[str, list[int]] = {}
        for index, (prefix, _) in enumerate(requests):
            by_prefix.setdefault(prefix, []).append(index)

        results: list[list[float]] = [[] for _ in requests]
        with torch.inference_mode():
            for prefix, indices in by_prefix.items():
                prefix_ids = self._ids(prefix, add_special_tokens=True)
                if not prefix_ids:
                    raise ValueError(f"Prefix {prefix!r} has no tokens")
                cache = DynamicCache()
                first = self._forward(prefix_ids, cache, last_only=True)[-1]
                for index in indices:
                    ids = self._ids(requests[index][1], add_special_tokens=False)
                    if not ids:
                        continue
                    scores = [float(first[ids[0]])]
                    if len(ids) > 1:
                        rest = self._forward(ids[:-1], cache, last_only=False)
                        cache.crop(len(prefix_ids))
                        scores += [
                            float(rest[position, token_id])
                            for position, token_id in enumerate(ids[1:])
                        ]
                    results[index] = scores
        return results

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """
        Return the text cut to its first max_tokens tokens.

        Args:
            text (str):
                The text to cut.
            max_tokens (int):
                The number of tokens to keep, at least 1.

        Returns:
            str: The text itself when it is short enough, otherwise its first
                max_tokens tokens decoded.
        """
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
        ids = self._ids(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        return self.tokenizer.decode(ids[:max_tokens])
