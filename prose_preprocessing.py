"""Paragraph preprocessing for plain-text books from Project Gutenberg."""

import re


BOOK_HEADING = re.compile(
    r"(?:CHAPTER|PART|BOOK|VOLUME|SECTION)\s+"
    r"(?:[IVXLCDM\d]+|ONE|TWO|THREE|FOUR|FIVE)(?:[.:].*)?",
    re.I,
)


def _gutenberg_prose_body(text: str) -> str:
    """Remove the license wrapper and front matter before the book's body."""
    start = re.search(r"^\*\*\* START OF .*?\*\*\*[^\S\n]*$", text, re.M)
    if start:
        text = text[start.end():]
    end = re.search(r"^\*\*\* END OF .*?\*\*\*[^\S\n]*$", text, re.M)
    if end:
        text = text[:end.start()]

    contents = re.search(r"^[ \t]*CONTENTS[ \t]*$", text, re.I | re.M)
    if start and contents:
        heading = re.search(
            r"^(?:PART|BOOK|CHAPTER)\s+(?:[IVXLCDM\d]+|ONE|TWO|THREE|FOUR|FIVE)[ \t]*$",
            text[contents.end():], re.M,
        )
        if heading:
            text = text[contents.end() + heading.start():]
    return text


def _is_heading(line: str) -> bool:
    if BOOK_HEADING.fullmatch(line) or re.fullmatch(r"[IVXLCDM]+\.?", line):
        return True
    return line.isupper() and len(line.split()) <= 20 and line[-1] not in ".!?"


def prepare_prose_segments(text: str) -> list[str]:
    """Join printed line wraps while keeping separate paragraphs as segments.

    Strip Gutenberg license/front matter and standalone part/chapter headings.
    Preserve punctuation, case, contractions, and numbers within prose. Repair
    end-of-line word splits, preserving compounds observed intact elsewhere.
    A blank line ends a paragraph; no segment crosses that boundary.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    text = _gutenberg_prose_body(text)
    text = re.sub(r"(?<!\w)_|_(?!\w)", "", text)
    compounds = {word.casefold() for word in re.findall(r"[^\W\d_]+-[^\W\d_]+", text)}

    def join_hyphenated(match):
        left, right = match.groups()
        if right.casefold() in {"and", "or", "nor"}:
            return left + "- " + right
        compound = left + "-" + right
        return compound if compound.casefold() in compounds else left + right

    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        while lines and _is_heading(lines[0]):
            lines.pop(0)
        if not lines:
            continue
        paragraph = "\n".join(lines)
        paragraph = re.sub(r"\u00ad[ \t]*\n[ \t]*", "", paragraph).replace("\u00ad", "")
        paragraph = re.sub(r"([^\W\d_]+)-[ \t]*\n[ \t]*([^\W\d_]+)", join_hyphenated, paragraph)
        paragraph = " ".join(paragraph.split())
        if any(char.isalpha() for char in paragraph):
            paragraphs.append(paragraph)
    return paragraphs
