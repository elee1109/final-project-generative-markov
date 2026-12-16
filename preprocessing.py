from collections import Counter
import re
from typing import TYPE_CHECKING, Iterable, Mapping, Optional

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def load_text(path: str, encoding: str = "utf-8") -> str:
    raise NotImplementedError


def clean_text(text: str) -> str:
    """Remove HTTP(S) and www. URLs before tokenization.

    Replace links with a space so surrounding words cannot merge. Preserve
    trailing sentence punctuation, case, contractions, and line breaks (which
    delimit posts in the archive). Bare domains such as example.com are kept.
    """
    def remove_url(match: re.Match[str]) -> str:
        matched = match.group(0)
        url = matched.rstrip(".,!?;:)]}\"'")
        return " " + matched[len(url):]

    return re.sub(r'\b(?:https?://|www\.)[^\s<>"]+', remove_url, text, flags=re.IGNORECASE)


def strip_retruth_marker(text: str) -> str:
    """Remove usernames and RT/RE@ markers throughout a social-media post.

    Discard each whitespace-delimited item containing @ before tokenization,
    including emails and handles glued to an opening word. Remove standalone
    RT markers (case-insensitive, including RT:) without matching ordinary
    words such as party or support. RE is removed only when it prefixes @.
    Also recognize spaced handles such as RT @ someone.
    """
    text = re.sub(r"\b(?:RT|RE)[^\S\r\n]*(?=@)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\S)@[^\S\r\n]+(?=\S)", "@", text)
    text = re.sub(r"\S*@\S*|\S*\bRT\b\S*", " ", text, flags=re.IGNORECASE)
    return text.strip()


def tokenize(text: str, mode: str = "word") -> list[str]:
    """Tokenize one post as words or individual Unicode characters.

    Word mode preserves case, keeps contractions together, and separates
    punctuation. Character mode preserves every character, including spaces,
    punctuation, and curly apostrophes. Add boundary markers after tokenizing.
    """
    if mode == "character":
        return list(text)
    if mode != "word":
        raise ValueError("mode must be 'word' or 'character'")
    text = text.replace("’", "'")
    pattern = r"\w+(?:'\w+)*|[^\w\s]"
    return re.findall(pattern, text)


def _normalize_word(token: str, lowercase: bool) -> Optional[str]:
    """Apply the shared word-filtering rules for corpus frequency analysis."""
    word = token.replace("’", "'")
    if re.fullmatch(r"[^\W\d_]+(?:'[^\W\d_]+)*", word):
        return word.lower() if lowercase else word
    return None


def calculate_word_frequencies(
    tokens: Iterable[str], *, lowercase: bool = True
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for token in tokens:
        word = _normalize_word(token, lowercase)
        if word is not None:
            counts[word] += 1
    return counts


def calculate_ngram_frequencies(
    posts: Iterable[Iterable[str]],
    *,
    min_n: int = 2,
    max_n: int = 5,
    lowercase: bool = True,
    words_only: bool = True,
) -> dict[int, Counter[tuple[str, ...]]]:
  
    if (
        not isinstance(min_n, int)
        or isinstance(min_n, bool)
        or not isinstance(max_n, int)
        or isinstance(max_n, bool)
    ):
        raise TypeError("min_n and max_n must be integers")
    if min_n < 1 or max_n < min_n:
        raise ValueError("Require 1 <= min_n <= max_n")
    if isinstance(posts, str):
        raise TypeError("Pass separate tokenized posts, not a text string")

    counts: dict[int, Counter[tuple[str, ...]]] = {
        n: Counter() for n in range(min_n, max_n + 1)
    }
    for post in posts:
        if isinstance(post, str):
            raise TypeError("Each post must be a token sequence; tokenize each post first")
        tokens = []
        for token in post:
            if words_only:
                word = _normalize_word(token, lowercase)
            else:
                word = token.lower() if lowercase else token
            if word is not None:
                tokens.append(word)

        for n, counter in counts.items():
            counter.update(
                tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
            )
    return counts


def plot_zipf(
    frequencies: Mapping[str, int],
    *,
    ax: Optional["Axes"] = None,
    title: str = "Word frequencies and Zipf's Law",
    show_reference: bool = True,
) -> "Axes":
    
    if not frequencies:
        raise ValueError("Cannot plot an empty word-frequency distribution")
    counts = sorted(frequencies.values(), reverse=True)
    if any(count <= 0 for count in counts):
        raise ValueError("Word counts must all be positive")

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ranks = range(1, len(counts) + 1)
    ax.loglog(ranks, counts, label="Observed word counts")
    if show_reference:
        ax.loglog(
            ranks,
            [counts[0] / rank for rank in ranks],
            linestyle="--",
            label="Zipf reference: C/r",
        )
    ax.set_xlabel("Word rank (log scale)")
    ax.set_ylabel("Word count (log scale)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    return ax


def add_sentence_tokens(tokens: list[str], k: int = 1) -> list[str]:
    raise NotImplementedError
