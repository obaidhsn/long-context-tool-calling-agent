"""Checks that need no GPU or torch:  python -m unittest kvsim.tests.test_pure"""

import json
import tempfile
import unittest
from pathlib import Path

from kvsim.methods import METHODS, get
from kvsim.server import common_prefix, parse_output


class ParseOutput(unittest.TestCase):
    def test_thinking_and_call(self):
        text = ('<think>\nneed the price\n</think>\n\n<tool_call>\n{"name": "get_stock_info", '
                '"arguments": {"symbol": "NVDA"}}\n</tool_call>')
        reasoning, content, calls = parse_output(text)
        self.assertEqual(reasoning, "need the price")
        self.assertEqual(content, "")
        self.assertEqual(calls[0]["function"]["name"], "get_stock_info")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"symbol": "NVDA"})

    def test_two_calls_and_text(self):
        text = ('</think>ok <tool_call>{"name": "a", "arguments": {}}</tool_call>\n'
                '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>')
        _, content, calls = parse_output(text)
        self.assertEqual([c["function"]["name"] for c in calls], ["a", "b"])
        self.assertEqual(content, "ok")

    def test_bad_json_stays_in_content(self):
        _, content, calls = parse_output('<tool_call>{"name": "a", "arguments": {</tool_call>')
        self.assertEqual(calls, [])
        self.assertIn("<tool_call>", content)

    def test_runaway_thinking(self):
        reasoning, content, calls = parse_output("<think>\nstill thinking")
        self.assertEqual((reasoning, content, calls), ("still thinking", "", []))

    def test_plain_answer(self):
        self.assertEqual(parse_output("Done."), ("", "Done.", []))


class Methods(unittest.TestCase):
    def test_sizes(self):
        self.assertAlmostEqual(get("f16").kib_per_token(16384), 112.0)
        self.assertAlmostEqual(get("q8_0").kib_per_token(16384), 59.5)
        self.assertAlmostEqual(get("q4_0").kib_per_token(16384), 31.5)
        self.assertLess(get("kivi2").kib_per_token(16384), get("kivi4").kib_per_token(16384))
        self.assertLess(get("kivi4_r0").kib_per_token(16384), get("kivi4").kib_per_token(16384))

    def test_prefix(self):
        self.assertEqual(common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(common_prefix([], [1]), 0)


class Summary(unittest.TestCase):
    def test_summary_runs(self):
        from kvsim import summarize
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in ("f16", "kivi2"):
                for seed in (0, 1):
                    d = root / "harness" / f"{method}_seed{seed}"
                    d.mkdir(parents = True)
                    (d / "bfcl_scores.json").write_text(json.dumps({"official_session_success_rate": 0.33,
                        "harness_per_turn_accuracy": 0.6, "official_per_turn_accuracy": 0.7}))
                    session = {"task": "a1_long_context_1", "session_success": seed == 0, "turns_passed": 2,
                               "n_turns_run": 3, "n_calls": 5, "n_calls_valid": 5, "aborted": None, "n_requests": 4,
                               "total_decode_tokens": 2000, "total_cached_tokens": 900, "total_prompt_tokens": 1000,
                               "session_wall_ms": 600000}
                    (d / "sessions.jsonl").write_text(json.dumps(session) + "\n")
            (root / "kld.json").write_text(json.dumps({"window": 8192, "chunk": 512, "windows": 3,
                "validation": {"tokens": 512, "kld_mean": 0.001, "top1_agree": 0.99, "decode_kld_mean": 0.001},
                "methods": {"kivi2": {"kld_mean": 0.02, "kld_p99": 0.2, "top1_agree_pct": 90.0,
                                      "kib_per_token_16k": 21.0, "gib_16k": 0.33, "gib_32k": 0.66}}}))
            import sys
            sys.argv = ["x", str(root)]
            summarize.main()
            text = (root / "SUMMARY.md").read_text()
            self.assertIn("| kivi2 | 2 | 1/2 |", text)
            self.assertIn("100.0%", text)


if __name__ == "__main__":
    unittest.main()
