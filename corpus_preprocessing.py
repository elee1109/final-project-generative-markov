"""Partially implemented using ChatGPT-6.1 astra"""

import re

from prose_preprocessing import prepare_prose_segments


POETRY_TITLES = {
    "THE SONNETS",
    "A LOVER'S COMPLAINT",
    "THE PASSIONATE PILGRIM",
    "THE PHOENIX AND THE TURTLE",
    "THE RAPE OF LUCRECE",
    "VENUS AND ADONIS",
}
STRUCTURAL_HEADING = re.compile(r"^(?:ACT\s+[IVXLCDM\d]+\b|SCENE\b)", re.I)
STAGE_DIRECTION = re.compile(
    r"^(?:Enter|Exit|Exeunt|Re-enter|Reenter|Flourish|Alarums?|Sennet|"
    r"Hautboys|Trumpets|Thunder|Lightning|Music|A flourish)\b", re.I
)


def _title_key(line: str) -> str:
    return " ".join(line.replace("’", "'").split()).upper()


def _gutenberg_body(text: str) -> str:
    start = re.search(r"^\*\*\* START OF .*?\*\*\*[^\S\n]*$", text, re.M)
    if start:
        text = text[start.end():]
    end = re.search(r"^\*\*\* END OF .*?\*\*\*[^\S\n]*$", text, re.M)
    return text[:end.start()] if end else text


def _works(text: str) -> list[tuple[str, str]]:
    """Use the collection's contents list to locate successive work headings."""
    lines = text.splitlines()
    titles = []
    cursor = 0
    for i, line in enumerate(lines):
        if line.strip().casefold() != "contents":
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        while j < len(lines) and lines[j].strip() and lines[j].strip().isupper():
            titles.append(_title_key(lines[j]))
            j += 1
        if titles and titles[0] == "THE SONNETS":
            cursor = j
            break
        titles = []

    if not titles:
        title = next((_title_key(line) for line in lines if line.strip()), "")
        return [(title, text)]

    starts = []
    for title in titles:
        heading = (
            "THE LIFE AND DEATH OF KING RICHARD THE SECOND"
            if title == "KING RICHARD THE SECOND" else title
        )
        index = next(
            (i for i in range(cursor, len(lines)) if _title_key(lines[i]) == heading),
            None,
        )
        if index is None:
            raise ValueError(f"Could not locate Shakespeare work heading: {heading}")
        starts.append((title, index))
        cursor = index + 1

    works = []
    for i, (title, start) in enumerate(starts):
        stop = starts[i + 1][1] if i + 1 < len(starts) else len(lines)
        works.append((title, "\n".join(lines[start + 1:stop])))
    return works


def _play_body(text: str) -> str:
    """Skip the per-play contents and cast list before collecting speeches."""
    lines = text.splitlines()
    setting = next(
        (i for i, line in enumerate(lines) if re.match(r"^SCENE\s*[:.—]", line.strip(), re.I)),
        None,
    )
    if setting is not None:
        return "\n".join(lines[setting + 1:])
    cast = next(
        (i for i, line in enumerate(lines) if line.strip().casefold().startswith("dramatis person")),
        None,
    )
    if cast is not None:
        start = next(
            (i for i in range(cast + 1, len(lines)) if STRUCTURAL_HEADING.match(lines[i].strip())),
            len(lines),
        )
        return "\n".join(lines[start:])
    return text


def _is_speaker(line: str) -> bool:
    if line in {"PROLOGUE", "EPILOGUE", "CHORUS"}:
        return True
    return (
        line.endswith(".")
        and line.isupper()
        and all(char.isalpha() or char.isdigit() or char in " .'-’" for char in line)
    )


def _speeches(text: str) -> list[str]:
    text = re.sub(r"\[.*?\]", " ", _play_body(text), flags=re.S).replace("_", "")
    segments = []
    speech = []
    active = False
    for block in re.split(r"\n\s*\n", text):
        lines = [" ".join(line.split()) for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        first = lines[0]
        if STRUCTURAL_HEADING.match(first) or first.casefold().startswith(("contents", "dramatis person")):
            if speech:
                segments.append(" ".join(speech))
                speech = []
            active = False
            continue
        if STAGE_DIRECTION.match(first):
            continue
        if _is_speaker(first):
            if speech:
                segments.append(" ".join(speech))
            speech = []
            active = True
            lines = lines[1:]
        if active:
            speech.extend(lines)
    if speech:
        segments.append(" ".join(speech))
    return segments


def _poetry_segments(title: str, text: str) -> list[str]:
    lines = text.splitlines()
    repeated = [i for i, line in enumerate(lines) if _title_key(line) == title]
    if repeated:
        lines = lines[repeated[-1] + 1:]
    signature = [i for i, line in enumerate(lines) if _title_key(line) == "WILLIAM SHAKESPEARE."]
    if signature:
        lines = lines[signature[-1] + 1:]
    if title == "THE SONNETS" and any(line.strip().isdigit() for line in lines):
        sonnets = []
        verse = []
        active = False
        for line in lines:
            line = " ".join(line.split())
            if line.isdigit():
                if verse:
                    sonnets.append(" ".join(verse))
                verse = []
                active = True
            elif active and line:
                verse.append(line)
        if verse:
            sonnets.append(" ".join(verse))
        return sonnets
    blocks = re.split(r"\n\s*\n", "\n".join(lines))
    segments = []
    skip_argument = False
    for block in blocks:
        verse = []
        for raw_line in block.splitlines():
            line = re.sub(r"\s{2,}\d+\s*$", "", raw_line).strip().replace("_", "")
            if line:
                verse.append(line)
        if not verse:
            continue
        if _title_key(verse[0]) == "THE ARGUMENT.":
            skip_argument = True
            continue
        if skip_argument:
            skip_argument = False
            continue
        if len(verse) == 1 and (
            re.fullmatch(r"(?:\d+|[IVXLCDM]+)\.?", verse[0])
            or _title_key(verse[0]) in POETRY_TITLES | {"FINIS", "FINIS."}
        ):
            continue
        segments.append(" ".join(verse))
    return segments


def prepare_training_segments(text: str, profile: str = "lines") -> list[str]:
    """Return separate sequences before tokenization or punctuation removal.

    'lines' reproduces the original one-nonempty-line behavior. 'shakespeare'
    uses the supplied Gutenberg edition's structure: one speech per dramatic
    turn, one sonnet per numbered block, and one stanza per other poetry block.
    It removes contents, cast/speaker labels, directions, and book boilerplate.
    'prose' joins wrapped lines into paragraphs and removes Gutenberg boilerplate.
    Shakespeare processing is edition-aware, not a universal drama parser.
    """
    if profile == "lines":
        return [line.strip() for line in text.splitlines() if line.strip()]
    if profile == "prose":
        return prepare_prose_segments(text)
    if profile != "shakespeare":
        raise ValueError("profile must be 'lines', 'shakespeare', or 'prose'")
    segments = []
    for title, work in _works(_gutenberg_body(text)):
        if title in POETRY_TITLES:
            segments.extend(_poetry_segments(title, work))
        else:
            segments.extend(_speeches(work))
    return segments
