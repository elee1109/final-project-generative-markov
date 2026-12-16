# Generative Markov Text Models

Generate text using word-level or character-level Markov models trained on Truth
Social posts, Shakespeare, Dostoyevsky, or your own text.

## Requirements

- Python **3.9 or newer**.
- The project’s Python files and `data/` directory kept together.


## Run `main.py`

Open a terminal in the project folder (the folder containing `main.py`).

### macOS / Linux

```bash
python3 --version
python3 -X utf8 main.py
```

### Windows (PowerShell or Command Prompt)

```powershell
py --version
py -X utf8 main.py
```

The default run uses the Truth Social corpus, word-level tokens, and punctuation.
It trains models of orders **1–5**, prints **three generated passages per order**,
and finishes with a table of five-word overlap with the training corpus. Higher
overlap means more generated five-word sequences also appear in the training text.
The command prints results to the terminal; it does not save an output file.

## Examples

These commands use `python3`; on Windows, replace it with `py` or `python`.

Choose a bundled training source:

```bash
python3 -X utf8 main.py --text trump
python3 -X utf8 main.py --text shakespeare
python3 -X utf8 main.py --text dostoyevsky
```

Generate with character-level models:

```bash
python3 -X utf8 main.py --text shakespeare --mode character
```

Remove punctuation before training word-level models:

```bash
python3 -X utf8 main.py --text trump --mode word --no-punctuation
```

Use your own UTF-8 text file or a directory of text files:

```bash
python3 -X utf8 main.py --text "data/my-text.txt"
python3 -X utf8 main.py --text "data/my-books"
```

Relative training-text paths are resolved from the project folder. Absolute paths
are also supported. Directories include all `.txt` files recursively. Custom
sources use prose preprocessing by default; use `--preprocessing lines` if each
line should be treated as a separate training segment:

```bash
python3 -X utf8 main.py --text "data/my-posts.txt" --preprocessing lines
```

## Command-line options

| Option | Values | Default |
| --- | --- | --- |
| `--text` | `trump`, `shakespeare`, `dostoyevsky`, or a file/directory path | `trump` |
| `--mode` | `word`, `character` | `word` |
| `--preprocessing` | `auto`, `lines`, `shakespeare`, `prose` | `auto` |
| `--no-punctuation` | Remove punctuation; valid only with word mode | Off |

`auto` selects the preprocessing profile configured for a bundled source, or
`prose` for a custom source. View the built-in help with:

```bash
python3 main.py --help
```

## Optional: run the notebook

The notebook `generativeMarkov.ipynb` includes additional analysis and plots.
Unlike `main.py`, it requires third-party packages. Create a virtual environment
and install them with the commands for your operating system.

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "jupyter>=1.1.1" "matplotlib>=3.9" "networkx>=3.2"
.venv/bin/python -m jupyter notebook generativeMarkov.ipynb
```

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install "jupyter>=1.1.1" "matplotlib>=3.9" "networkx>=3.2"
.\.venv\Scripts\python.exe -m jupyter notebook generativeMarkov.ipynb
```

Select the virtual environment’s Python kernel if prompted, then run cells from
the top. The notebook’s blend-generation block is currently enclosed in triple
quotes (`'''`); remove those enclosing lines to run that block before the later
detection section, which requires `blended_samples`.
