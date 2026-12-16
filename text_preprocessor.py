"""Configured preprocessing pipeline, independent of the Markov model."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

from corpus_preprocessing import prepare_training_segments
from preprocessing import clean_text, strip_retruth_marker, tokenize


@dataclass
class PreparedCorpus:
    """Aligned, unpadded segments for training and word-based evaluation."""

    profile: str
    mode: str
    token_segments: list[list[str]]
    word_segments: list[list[str]]


class TextPreprocessor:
    """Configure corpus boundaries, token mode, and punctuation handling once.

    Corpus-specific parsers and shared tokenization remain reusable helpers.
    This class coordinates them; it does not learn transition counts or add
    model-order-dependent boundary tokens.
    """

    def __init__(
        self, profile: str = "prose", mode: str = "word", *, no_punctuation: bool = False
    ) -> None:
        if profile not in {"lines", "shakespeare", "prose"}:
            raise ValueError("profile must be 'lines', 'shakespeare', or 'prose'")
        if mode not in {"word", "character"}:
            raise ValueError("mode must be 'word' or 'character'")
        if no_punctuation and mode != "word":
            raise ValueError("--no-punctuation requires --mode word")
        self.profile = profile
        self.mode = mode
        self.no_punctuation = no_punctuation

    def clean(self, text: str) -> str:
        """Remove URLs and, for line-based posts, usernames and RT/RE@ markers."""
        cleaned = clean_text(text)
        return strip_retruth_marker(cleaned) if self.profile == "lines" else cleaned

    def _word_tokens(self, text: str) -> list[str]:
        words = tokenize(text, mode="word")
        if self.no_punctuation:
            words = [word for word in words if any(char.isalnum() for char in word)]
        return words

    def tokenize(self, text: str) -> list[str]:
        """Tokenize already-cleaned text using this instance's configuration."""
        if self.mode == "word":
            return self._word_tokens(text)
        return tokenize(text, mode="character")

    def process(self, text: str) -> PreparedCorpus:
        """Segment, clean, and tokenize text while preserving segment boundaries.

        The configured profile is used independently of any filename. Evaluation
        always receives word tokens, even when model tokens are characters.
        Each call returns fresh collections.
        """
        token_segments = []
        word_segments = []
        for segment in prepare_training_segments(text, profile=self.profile):
            cleaned = self.clean(segment)
            words = self._word_tokens(cleaned)
            if words:
                word_segments.append(words)
                tokens = words if self.mode == "word" else self.tokenize(cleaned)
                token_segments.append(tokens)
        return PreparedCorpus(self.profile, self.mode, token_segments, word_segments)

    def process_file(
        self, path: Union[str, Path], *, encoding: str = "utf-8"
    ) -> PreparedCorpus:
        """Load a corpus using the configured profile, independent of its filename."""
        path = Path(path)
        return self.process(path.read_text(encoding=encoding))

    def process_path(
        self, path: Union[str, Path], *, encoding: str = "utf-8"
    ) -> PreparedCorpus:
        """Prepare one file or all .txt files recursively in a directory.

        Sort by relative path for repeatable training order. Process each file
        independently so Gutenberg wrappers are stripped for every book and
        neither paragraphs nor transition windows can cross file boundaries.
        """
        path = Path(path)
        if not path.is_dir():
            return self.process_file(path, encoding=encoding)
        files = sorted(
            (file for file in path.rglob("*") if file.is_file() and file.suffix.lower() == ".txt"),
            key=lambda file: file.relative_to(path).as_posix(),
        )
        if not files:
            raise ValueError(f"No .txt training files found in directory: {path}")
        token_segments = []
        word_segments = []
        for file in files:
            prepared = self.process_file(file, encoding=encoding)
            token_segments.extend(prepared.token_segments)
            word_segments.extend(prepared.word_segments)
        return PreparedCorpus(self.profile, self.mode, token_segments, word_segments)
