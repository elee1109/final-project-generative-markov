import argparse
from pathlib import Path
import random

from evaluation import build_five_word_reference, five_word_overlap
from markov_text_generator import MarkovTextGenerator
from text_preprocessor import TextPreprocessor


TEXT_SOURCES = {
    "trump": {"path": "data/truth_archive_clean.txt", "profile": "lines"},
    "shakespeare": {"path": "data/shakespeare.txt", "profile": "shakespeare"},
    "dostoyevsky": {"path": "data/Dostoyevsky", "profile": "prose"},
}


def resolve_text_source(source: str, preprocessing: str = "auto") -> tuple[Path, str]:

    project_dir = Path(__file__).resolve().parent
    config = TEXT_SOURCES.get(source)
    path = Path(config["path"] if config is not None else source).expanduser()
    if not path.is_absolute():
        path = project_dir / path
    path = path.resolve()
    if not (path.is_file() or path.is_dir()):
        raise FileNotFoundError(f"Training text path not found: {path}")
    if config is None:
        config = next(
            (entry for entry in TEXT_SOURCES.values()
             if (project_dir / Path(entry["path"]).expanduser()).resolve() == path),
            None,
        )
    profile = config["profile"] if config is not None else "prose"
    if preprocessing != "auto":
        profile = preprocessing
    return path, profile


def main(
    mode: str = "word", *, no_punctuation: bool = False, source: str = "trump",
    preprocessing: str = "auto",
) -> None:
    """Compare orders 1-5 using word or character tokens and five-word overlap."""
    path, profile = resolve_text_source(source, preprocessing=preprocessing)
    preprocessor = TextPreprocessor(profile=profile, mode=mode, no_punctuation=no_punctuation)
    corpus = preprocessor.process_path(path)
    print(f"Training text: {path.name}" + (" (all .txt files)" if path.is_dir() else ""))
    print(f"Preprocessing: {corpus.profile}")

    training_phrases = build_five_word_reference(corpus.word_segments)
    results = []
    max_tokens = 80 if corpus.mode == "word" else 400

    for k in range(1, 6):
        model = MarkovTextGenerator(k=k, mode=corpus.mode)
        model.fit_data(
            ["<START>"] * k + tokens + ["<END>"]
            for tokens in corpus.token_segments
        )
        print(f"\nTrained {corpus.mode}-level order-{k} model on {len(corpus.token_segments):,} segments.")

        generated_posts = []
        for i, seed in enumerate((42, 43, 44), start=1):
            random.seed(seed)
            generated = model.generate(max_tokens=max_tokens, temperature=1.0)
            generated_posts.append(generated)
            print(f"\nGenerated post {i}:")
            print(generated)

        results.append((k, five_word_overlap(generated_posts, training_phrases)))

    print("\nNormalized five-word overlap with training posts:")
    print("k | Matching windows | Total windows | Overlap")
    for k, score in results:
        percentage = f"{score.percentage:.2f}%" if score.percentage is not None else "N/A"
        print(f"{k} | {score.matching_windows} | {score.total_windows} | {percentage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Markov text model orders 1-5.")
    parser.add_argument(
        "--text",
        dest="source",
        default="trump",
        help="Training text: trump (default), shakespeare, dostoyevsky, or a file/directory path relative to the project. Directories include all .txt files recursively.",
    )
    parser.add_argument("--mode", choices=("word", "character"), default="word")
    parser.add_argument(
        "--preprocessing", choices=("auto", "lines", "shakespeare", "prose"), default="auto",
        help="Auto uses the selected source's configured profile; custom files default to prose.",
    )
    parser.add_argument(
        "--no-punctuation",
        action="store_true",
        help="Remove punctuation before training (word mode only; keeps contractions and numbers).",
    )
    args = parser.parse_args()
    if args.no_punctuation and args.mode != "word":
        parser.error("--no-punctuation requires --mode word")
    try:
        main(
            mode=args.mode, no_punctuation=args.no_punctuation, source=args.source,
            preprocessing=args.preprocessing,
        )
    except (OSError, UnicodeDecodeError, ValueError) as error:
        parser.error(str(error))
