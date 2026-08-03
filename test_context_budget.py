"""Tests for context-budget. Run with: python3 -m unittest -v (or pytest)."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

import context_budget as cb


class TokenizerTest(unittest.TestCase):
    def test_heuristic_is_chars_over_four(self):
        tok = cb.Tokenizer("heuristic")
        self.assertEqual(tok.count("a" * 40), 10)
        self.assertEqual(tok.count(""), 0)
        # Non-empty text always costs at least one token.
        self.assertEqual(tok.count("x"), 1)

    def test_heuristic_scales_with_length(self):
        tok = cb.Tokenizer("heuristic")
        self.assertLess(tok.count("hello"), tok.count("hello world " * 10))


class BudgetParsingTest(unittest.TestCase):
    def test_plain_numbers_and_shorthand(self):
        self.assertEqual(cb.parse_budget("128000"), 128000)
        self.assertEqual(cb.parse_budget("128k"), 128000)
        self.assertEqual(cb.parse_budget("1M"), 1_000_000)
        self.assertEqual(cb.parse_budget("1,024"), 1024)

    def test_named_budgets(self):
        self.assertEqual(cb.parse_budget("gpt-4o"), 128000)
        self.assertEqual(cb.parse_budget("CLAUDE"), 200000)

    def test_unknown_budget_raises(self):
        with self.assertRaises(Exception):
            cb.parse_budget("banana")


class HelpersTest(unittest.TestCase):
    def test_human_tokens(self):
        self.assertEqual(cb.human_tokens(500), "500")
        self.assertEqual(cb.human_tokens(1500), "1.5k")
        self.assertEqual(cb.human_tokens(2_500_000), "2.50M")

    def test_bar_fills_and_overflows(self):
        self.assertEqual(cb.bar(0.0, width=10), "░" * 10)
        self.assertEqual(cb.bar(1.0, width=10), "█" * 10)
        self.assertTrue(cb.bar(1.5, width=10).endswith("!"))

    def test_binary_detection(self):
        with tempfile.TemporaryDirectory() as d:
            text = os.path.join(d, "a.txt")
            with open(text, "w") as fh:
                fh.write("just some plain text here\n")
            binary = os.path.join(d, "b.bin")
            with open(binary, "wb") as fh:
                fh.write(b"\x00\x01\x02\x03PNG\x00\xff")
            self.assertFalse(cb.is_probably_binary(text))
            self.assertTrue(cb.is_probably_binary(binary))


class ScanTest(unittest.TestCase):
    def _make_tree(self, root):
        os.makedirs(os.path.join(root, "src"))
        os.makedirs(os.path.join(root, "node_modules", "pkg"))
        with open(os.path.join(root, "README.md"), "w") as fh:
            fh.write("# hi\n" + "word " * 100)
        with open(os.path.join(root, "src", "main.py"), "w") as fh:
            fh.write("print('hello')\n" * 50)
        with open(os.path.join(root, "node_modules", "pkg", "x.js"), "w") as fh:
            fh.write("junk " * 1000)  # should be ignored
        with open(os.path.join(root, "logo.bin"), "wb") as fh:
            fh.write(b"\x00" * 200)   # binary, should be skipped

    def test_scan_counts_text_ignores_junk(self):
        tok = cb.Tokenizer("heuristic")
        with tempfile.TemporaryDirectory() as d:
            self._make_tree(d)
            entries, skipped = cb.scan(d, tok, ignore_dirs=cb.DEFAULT_IGNORE_DIRS)
            paths = {e.path for e in entries}
            self.assertIn("README.md", paths)
            self.assertIn(os.path.join("src", "main.py"), paths)
            # node_modules pruned entirely.
            self.assertFalse(any("node_modules" in p for p in paths))
            # Binary file surfaced as skipped, not counted.
            self.assertNotIn("logo.bin", paths)
            self.assertTrue(any(p == "logo.bin" for p, _ in skipped))

    def test_entries_sorted_biggest_first(self):
        tok = cb.Tokenizer("heuristic")
        with tempfile.TemporaryDirectory() as d:
            self._make_tree(d)
            entries, _ = cb.scan(d, tok, ignore_dirs=cb.DEFAULT_IGNORE_DIRS)
            counts = [e.tokens for e in entries]
            self.assertEqual(counts, sorted(counts, reverse=True))

    def test_no_default_ignore_includes_node_modules(self):
        tok = cb.Tokenizer("heuristic")
        with tempfile.TemporaryDirectory() as d:
            self._make_tree(d)
            entries, _ = cb.scan(d, tok, ignore_dirs=set())
            self.assertTrue(any("node_modules" in e.path for e in entries))


class TreeTest(unittest.TestCase):
    def test_folder_tokens_are_sum_of_files(self):
        entries = [
            cb.Entry(os.path.join("src", "a.py"), 100, 400),
            cb.Entry(os.path.join("src", "b.py"), 50, 200),
            cb.Entry("top.md", 10, 40),
        ]
        tree = cb.build_tree(entries, "proj")
        self.assertEqual(tree.tokens, 160)
        self.assertEqual(tree.children["src"].tokens, 150)
        self.assertEqual(tree.children["src"].files, 2)


class CliTest(unittest.TestCase):
    def test_run_end_to_end_list_and_tree(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.txt"), "w") as fh:
                fh.write("hello world " * 500)
            for mode in ([], ["--tree"]):
                out = io.StringIO()
                with redirect_stdout(out):
                    rc = cb.run([d, "--budget", "1k"] + mode)
                text = out.getvalue()
                self.assertEqual(rc, 0)
                self.assertIn("Total tokens", text)
                self.assertIn("OVER BUDGET", text)  # 6000 chars > 1k tokens

    def test_run_single_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "one.txt")
            with open(f, "w") as fh:
                fh.write("a" * 400)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cb.run([f, "--budget", "1000"])
            self.assertEqual(rc, 0)
            self.assertIn("Files counted : 1", out.getvalue())

    def test_missing_path_errors(self):
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cb.run(["/no/such/path/xyz", "--budget", "1k"])
        self.assertEqual(rc, 2)
        self.assertIn("no such file", err.getvalue())

    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as d:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cb.run([d])
            self.assertEqual(rc, 0)
            self.assertIn("No countable text files", out.getvalue())


if __name__ == "__main__":
    unittest.main()
