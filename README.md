# context-budget

Measure how many LLM tokens a directory would cost — a `tokei`-style breakdown,
but counted in **tokens** instead of lines.

Long context windows are large but slow and expensive. Before you feed a repo
(or a docs folder, or a pile of logs) to an AI tool, `context-budget` shows you
*which files eat the token budget* and how close the whole thing sits to a target
context window.

```
context_budget.py          3.4k   46.4%  ███████████░░░░░░░░░░░░░
latin-glossary.json        2.1k   29.2%  ███████░░░░░░░░░░░░░░░░░
test_context_budget.py     1.6k   21.9%  █████░░░░░░░░░░░░░░░░░░░
IDEA.md                     185    2.5%  █░░░░░░░░░░░░░░░░░░░░░░░

Files counted : 4
Total tokens  : 7.4k (7,368)
Budget        : 200.0k (200,000)  → 3.7% used, within budget
Budget meter  : █░░░░░░░░░░░░░░░░░░░░░░░ 4%
```

## What it does

- Walks a directory, counts tokens per text file, and ranks the biggest
  budget hogs first with a percent-of-budget bar.
- Aggregates into a folder tree (`--tree`) so you can see which subtree is heavy.
- Compares the total against a target context window and tells you whether you
  are within budget or over it.
- Skips the usual noise by default (`.git`, `node_modules`, `__pycache__`,
  virtualenvs, build output, …) and detects/skips binary files so counts stay
  meaningful. Skipped files are reported, never hidden.

## Requirements

Python 3.8+ — **standard library only**, no installation needed.

Token counts use a fast, well-established heuristic (~4 characters per token).
If you want exact counts and have [`tiktoken`](https://pypi.org/project/tiktoken/)
installed, pass `--tokenizer tiktoken`.

## How to run it

From this directory:

```bash
# Ranked list of the biggest files in the current directory (default budget 128k)
python3 context_budget.py .

# Point it anywhere, against a named model's context window
python3 context_budget.py /path/to/repo --budget gpt-4o

# Folder tree with per-folder totals
python3 context_budget.py /path/to/repo --tree --budget 200k

# Show every file, not just the top 20
python3 context_budget.py . --top 0

# Exact counts (requires: pip install tiktoken)
python3 context_budget.py . --tokenizer tiktoken
```

Useful options (`python3 context_budget.py --help` for the full list):

| Option | Meaning |
| --- | --- |
| `-b, --budget SIZE` | Target window: a number (`128000`), shorthand (`128k`, `1m`), or name (`gpt-4`, `gpt-4o`, `claude`, `gemini`). Default `128k`. |
| `-n, --top N` | Show only the N biggest files in list mode (`0` = all). Default `20`. |
| `-t, --tree` | Folder tree with per-folder totals instead of a flat list. |
| `--tokenizer` | `heuristic` (default, no deps) or `tiktoken` (exact). |
| `--no-default-ignore` | Do not skip `.git`, `node_modules`, etc. |
| `--max-bytes N` | Skip files larger than N bytes (default 5,000,000). |

## What "working correctly" looks like

Run the test suite — all tests should pass:

```bash
python3 -m unittest -v
```

Expected tail:

```
Ran 16 tests in 0.0XXs

OK
```

Concrete success metric: point it at a directory of known text files and the
reported **Total tokens** should be within roughly ±15% of a real tokenizer's
count (the heuristic averages ~4 chars/token), the files should be listed
**largest-first**, each folder total in `--tree` mode should equal the sum of
its files, and the budget line should read `OVER BUDGET` exactly when the total
exceeds `--budget`. You can verify the exactness of the heuristic on your own
content by comparing `--tokenizer heuristic` against `--tokenizer tiktoken`.
