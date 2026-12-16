from collections import Counter
import math
import random
from typing import Iterable, Optional


class MarkovTextGenerator:
    def __init__(self, k: int = 1, mode: str = "word") -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        if mode not in ("word", "character"):
            raise ValueError("mode must be 'word' or 'character'")
        self.k = k
        self.mode = mode
        self.next_word_counts: dict[tuple[str, ...], Counter[str]] = {}

    def fit(self, tokens: list[str]) -> None:
        self.fit_data([tokens])

    def fit_data(self, posts: Iterable[list[str]]) -> None:
        self.next_word_counts = {}

        for tokens in posts:
            for i in range(len(tokens) - self.k):
                context = tuple(tokens[i : i + self.k])
                next_token = tokens[i + self.k]

                if context not in self.next_word_counts:
                    self.next_word_counts[context] = Counter()
                self.next_word_counts[context][next_token] += 1

    def generate_blended(
        self,
        other: "MarkovTextGenerator",
        blend_weight: float = 0.5,
        max_words: int = 100,
        start: Optional[tuple[str, ...]] = None,
        temperature: float = 1.0,
        *,
        max_tokens: Optional[int] = None,
    ) -> str:
        if not math.isfinite(blend_weight) or not 0 <= blend_weight <= 1:
            raise ValueError("blend_weight must be finite and between 0 and 1")
        if self.k != other.k or self.mode != other.mode:
            raise ValueError("Blended models must have the same k and mode")
        if not self.next_word_counts or not other.next_word_counts:
            raise ValueError("Fit both models before generating blended text")

        blended = MarkovTextGenerator(k=self.k, mode=self.mode)
        for model, weight in ((self, 1 - blend_weight), (other, blend_weight)):
            if weight == 0:
                continue
            for context, counts in model.next_word_counts.items():
                total = sum(counts.values())
                probabilities = blended.next_word_counts.setdefault(context, Counter())
                probabilities.update(
                    {token: weight * count / total for token, count in counts.items()}
                )

        return blended.generate(
            max_words=max_words,
            start=start,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def generate(
        self,
        max_words: int = 100,
        start: Optional[tuple[str, ...]] = None,
        temperature: float = 1.0,
        *,
        max_tokens: Optional[int] = None,
    ) -> str:
        limit = max_words if max_tokens is None else max_tokens
        if limit < 0:
            raise ValueError("The output token limit must be non-negative")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if not self.next_word_counts:
            raise ValueError("Fit the model before generating text")
        if start is not None and len(start) != self.k:
            raise ValueError("start must contain exactly k tokens")
        if limit == 0:
            return ""
        separator = "" if self.mode == "character" else " "

        if start is not None:
            context = tuple(start)
        else:
            context = ("<START>",) * self.k
            if context not in self.next_word_counts:
                context = random.choice(list(self.next_word_counts))

        output = []
        for token in context:
            if token == "<END>":
                return separator.join(output)
            if token != "<START>" and len(output) < limit:
                output.append(token)

        while len(output) < limit:
            counts = self.next_word_counts.get(context)
            if not counts:
                break

            candidates = list(counts)
            weights = list(counts.values())
            if temperature != 1.0:
                largest = max(weights)
                weights = [(count / largest) ** (1.0 / temperature) for count in weights]

            next_token = random.choices(candidates, weights=weights, k=1)[0]
            if next_token == "<END>":
                break
            if next_token != "<START>":
                output.append(next_token)
            context = context[1:] + (next_token,)

        return separator.join(output)
