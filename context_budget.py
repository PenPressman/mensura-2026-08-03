#!/usr/bin/env python3
"""context-budget (mensura) — measure how many LLM tokens a directory would cost.

A ``tokei``-style breakdown, but counted in tokens instead of lines. Point it at
a directory and it reports which files and folders eat the most of an LLM
context window, ranked biggest-first with a percent-of-budget bar.

Token counts default to a fast, dependency-free heuristic. If ``tiktoken`` is
installed you can opt into exact counts with ``--tokenizer tiktoken``.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field

# Directories that are almost never worth feeding to an LLM. Skipped by default;
# disable with --no-default-ignore.
DEFAULT_IGNORE_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".venv", "venv", "env", ".tox",
    "dist", "build", ".next", ".nuxt", "target", ".idea", ".vscode",
    ".gradle", "vendor", ".terraform", "__snapshots__",
}

# Named context-window sizes so users can say --budget gpt-4o instead of a number.
BUDGETS = {
    "gpt-3.5": 16_385, "gpt-4": 8_192, "gpt-4-turbo": 128_000,
    "gpt-4o": 128_000, "claude": 200_000, "gemini": 1_048_576,
}

# Roughly 4 characters per token is the widely-cited English/code average.
CHARS_PER_TOKEN = 4.0


def parse_budget(value: str) -> int:
    """Turn a budget like ``128k``, ``gpt-4o`` or ``200000`` into an int."""
    key = value.strip().lower()
    if key in BUDGETS:
        return BUDGETS[key]
    key = key.replace(",", "").replace("_", "")
    mult = 1
    if key.endswith("k"):
        mult, key = 1_000, key[:-1]
    elif key.endswith("m"):
        mult, key = 1_000_000, key[:-1]
    try:
        return int(round(float(key) * mult))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"unknown budget {value!r}; use a number (e.g. 128000, 128k) "
            f"or a name ({', '.join(sorted(BUDGETS))})"
        )


class Tokenizer:
    """Estimate the token count of a piece of text.

    ``heuristic`` divides character count by ~4 and is always available.
    ``tiktoken`` uses the real BPE encoder and is exact, but needs the package.
    """

    def __init__(self, method: str = "heuristic", encoding: str = "cl100k_base"):
        self.method = method
        self._encoder = None
        if method == "tiktoken":
            try:
                import tiktoken
            except ImportError:  # pragma: no cover - depends on environment
                raise SystemExit(
                    "tiktoken is not installed; run `pip install tiktoken` "
                    "or use --tokenizer heuristic (the default)."
                )
            self._encoder = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        if self._encoder is not None:
            return len(self._encoder.encode(text, disallowed_special=()))
        if not text:
            return 0
        return max(1, round(len(text) / CHARS_PER_TOKEN))


def is_probably_binary(path: str, sniff: int = 8192) -> bool:
    """Guess whether a file is binary by sniffing its first chunk.

    A NUL byte, or a high fraction of bytes outside the printable/whitespace
    range, marks it binary — those files are noise in a token budget.
    """
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(sniff)
    except OSError:
        return True
    if not chunk:
        return False
    if b"\x00" in chunk:
        return True
    text_bytes = bytes(range(32, 127)) + b"\n\r\t\f\b"
    nontext = sum(byte not in text_bytes for byte in chunk)
    return nontext / len(chunk) > 0.30


@dataclass
class Entry:
    """A single file's contribution to the budget."""
    path: str          # path relative to the scanned root
    tokens: int
    bytes: int


@dataclass
class TreeNode:
    """A folder in the aggregated tree, summing its descendants' tokens."""
    name: str
    tokens: int = 0
    bytes: int = 0
    files: int = 0
    children: dict = field(default_factory=dict)


def scan(root: str, tokenizer: Tokenizer, *, ignore_dirs: set,
         max_bytes: int = 5_000_000) -> tuple[list, list]:
    """Walk ``root`` and return ``(entries, skipped)``.

    ``entries`` is one :class:`Entry` per counted text file. ``skipped`` is a
    list of ``(relpath, reason)`` for files that were binary, too large, or
    unreadable — surfaced so the report never silently hides anything.
    """
    entries: list = []
    skipped: list = []
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in place so os.walk never descends them.
        dirnames[:] = sorted(d for d in dirnames if d not in ignore_dirs)
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            try:
                size = os.path.getsize(full)
            except OSError:
                skipped.append((rel, "unreadable"))
                continue
            if size > max_bytes:
                skipped.append((rel, f"too large ({human_bytes(size)})"))
                continue
            if is_probably_binary(full):
                skipped.append((rel, "binary"))
                continue
            try:
                with open(full, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                skipped.append((rel, "unreadable"))
                continue
            entries.append(Entry(rel, tokenizer.count(text), size))
    entries.sort(key=lambda e: e.tokens, reverse=True)
    return entries, skipped


def build_tree(entries: list, root_label: str) -> TreeNode:
    """Aggregate flat file entries into a folder tree with summed tokens."""
    root = TreeNode(root_label)
    for entry in entries:
        parts = entry.path.split(os.sep)
        node = root
        node.tokens += entry.tokens
        node.bytes += entry.bytes
        node.files += 1
        for part in parts[:-1]:
            child = node.children.get(part)
            if child is None:
                child = TreeNode(part)
                node.children[part] = child
            node = child
            node.tokens += entry.tokens
            node.bytes += entry.bytes
            node.files += 1
        # Leaf file itself, so a folder listing can show individual files too.
        node.children[parts[-1]] = TreeNode(
            parts[-1], entry.tokens, entry.bytes, files=0
        )
    return root


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024.0 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}GB"


def human_tokens(n: int) -> str:
    if n < 1_000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1_000:.1f}k"
    return f"{n / 1_000_000:.2f}M"


def bar(fraction: float, width: int = 24) -> str:
    """A unicode meter for ``fraction`` in [0, inf); overflow shown with '!'."""
    fraction = max(0.0, fraction)
    filled = int(round(min(fraction, 1.0) * width))
    if fraction > 1.0:
        return "█" * width + "!"
    return "█" * filled + "░" * (width - filled)


def format_report(entries, skipped, tree, *, budget, top, show_tree,
                  root_label) -> str:
    total = sum(e.tokens for e in entries)
    lines: list = []
    frac = total / budget if budget else 0.0

    if show_tree:
        lines.append(f"{root_label}  {human_tokens(tree.tokens)} tokens")
        _render_tree(tree, lines, budget, prefix="")
    else:
        shown = entries[: top] if top and top > 0 else entries
        name_w = max((len(e.path) for e in shown), default=4)
        name_w = min(max(name_w, 4), 60)
        for entry in shown:
            share = entry.tokens / total if total else 0.0
            lines.append(
                f"{_trunc(entry.path, name_w):<{name_w}}  "
                f"{human_tokens(entry.tokens):>7}  "
                f"{share * 100:5.1f}%  {bar(share)}"
            )
        remaining = len(entries) - len(shown)
        if remaining > 0:
            other = sum(e.tokens for e in entries[len(shown):])
            lines.append(
                f"{'… ' + str(remaining) + ' more files':<{name_w}}  "
                f"{human_tokens(other):>7}  "
                f"{(other / total * 100 if total else 0):5.1f}%"
            )

    lines.append("")
    lines.append(f"Files counted : {len(entries)}")
    lines.append(f"Total tokens  : {human_tokens(total)} ({total:,})")
    if budget:
        status = "OVER BUDGET" if total > budget else "within budget"
        lines.append(
            f"Budget        : {human_tokens(budget)} ({budget:,})  "
            f"→ {frac * 100:.1f}% used, {status}"
        )
        lines.append(f"Budget meter  : {bar(frac)} {frac * 100:.0f}%")
    if skipped:
        lines.append("")
        lines.append(f"Skipped {len(skipped)} file(s): "
                     + ", ".join(f"{p} ({why})" for p, why in skipped[:5])
                     + (" …" if len(skipped) > 5 else ""))
    return "\n".join(lines)


def _trunc(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return "…" + text[-(width - 1):]


def _render_tree(node: TreeNode, lines: list, budget: int, prefix: str) -> None:
    # Folders first (have children), each sorted by tokens descending.
    kids = sorted(node.children.values(), key=lambda n: n.tokens, reverse=True)
    for i, child in enumerate(kids):
        last = i == len(kids) - 1
        branch = "└── " if last else "├── "
        is_dir = bool(child.children)
        label = child.name + ("/" if is_dir else "")
        share = child.tokens / budget if budget else 0.0
        meta = f"{human_tokens(child.tokens):>7}"
        if budget:
            meta += f"  {share * 100:4.1f}%"
        lines.append(f"{prefix}{branch}{label:<32} {meta}")
        if is_dir:
            extension = "    " if last else "│   "
            _render_tree(child, lines, budget, prefix + extension)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="context-budget",
        description="Measure how many LLM tokens a directory would consume, "
                    "ranked against a target context window.",
    )
    p.add_argument("path", nargs="?", default=".",
                   help="directory (or single file) to scan (default: .)")
    p.add_argument("-b", "--budget", type=parse_budget, default=parse_budget("128k"),
                   metavar="SIZE",
                   help="context window to measure against: a number (128000), "
                        "shorthand (128k), or name (gpt-4o, claude, gemini). "
                        "Default: 128k")
    p.add_argument("-n", "--top", type=int, default=20, metavar="N",
                   help="show only the N biggest files in list mode "
                        "(0 = all). Default: 20")
    p.add_argument("-t", "--tree", action="store_true",
                   help="show a folder tree with per-folder totals instead of "
                        "a flat ranked list")
    p.add_argument("--tokenizer", choices=("heuristic", "tiktoken"),
                   default="heuristic",
                   help="token counter: 'heuristic' (~4 chars/token, no deps) "
                        "or 'tiktoken' (exact, needs the package)")
    p.add_argument("--encoding", default="cl100k_base",
                   help="tiktoken encoding name (default: cl100k_base)")
    p.add_argument("--no-default-ignore", action="store_true",
                   help="do not skip .git, node_modules, __pycache__, etc.")
    p.add_argument("--max-bytes", type=int, default=5_000_000, metavar="N",
                   help="skip files larger than N bytes (default: 5000000)")
    return p


def run(argv=None) -> int:
    args = build_parser().parse_args(argv)
    path = args.path
    if not os.path.exists(path):
        print(f"context-budget: {path}: no such file or directory",
              file=sys.stderr)
        return 2

    tokenizer = Tokenizer(args.tokenizer, args.encoding)
    ignore = set() if args.no_default_ignore else DEFAULT_IGNORE_DIRS

    if os.path.isfile(path):
        # Scanning a lone file: treat its parent as the root for labels.
        root = os.path.dirname(os.path.abspath(path)) or "."
        rel = os.path.basename(path)
        if is_probably_binary(path):
            print(f"context-budget: {rel} looks binary; nothing to count.",
                  file=sys.stderr)
            return 1
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        entries = [Entry(rel, tokenizer.count(text), os.path.getsize(path))]
        skipped: list = []
        root_label = rel
    else:
        entries, skipped = scan(path, tokenizer, ignore_dirs=ignore,
                                max_bytes=args.max_bytes)
        root_label = os.path.basename(os.path.abspath(path)) or path

    if not entries:
        print(f"No countable text files found in {path!r}.")
        if skipped:
            print(f"({len(skipped)} file(s) skipped as binary/large/unreadable.)")
        return 0

    tree = build_tree(entries, root_label)
    report = format_report(
        entries, skipped, tree,
        budget=args.budget, top=args.top, show_tree=args.tree,
        root_label=root_label,
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
