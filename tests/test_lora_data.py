"""Tests for the LoRA data pipeline that need no GPU, model or BFCL checkout.

  python3 -m unittest tests/test_lora_data.py -v

Covers: the dev/test leak check, which turns become examples, the val/train separation,
and (with jinja2 installed) that Qwen3's real chat template, as saved from llama-server,
lets train_lora.render find the target as "prompt is a prefix of the full text".
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lora import build_sft_data as B  # noqa: E402

SPLIT = {"classes": ["TradingBot", "MessageAPI"], "test": ["T1", "T2"], "trace": ["D1", "D2", "D3", "D4"],
         "extra_test": ["a1_long_context_1"], "extra_trace": ["a1_long_context_5"]}
TOOLS = [{"type": "function", "function": {"name": "get_stock_info", "description": "Get stock info",
                                           "parameters": {"type": "object", "properties": {
                                               "symbol": {"type": "string"}}, "required": ["symbol"]}}}]


def call(name, args, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def transcript(task, turn, step, history, content="", reasoning="thinking...", calls=None, finish="tool_calls"):
    return {"task": task, "turn": turn, "step": step, "seed": 0, "thinking": True, "finish_reason": finish,
            "messages": history, "tools": TOOLS,
            "response": {"content": content, "reasoning_content": reasoning, "tool_calls": calls or []}}


def make_run(root: Path, name: str, tasks: dict, official=True, thinking=True,
             model="/m/qwen3-1.7b-f16.gguf") -> Path:
    """tasks: task -> list of turns; each turn = (passed, [(finish, valid_call)] per step)."""
    run = root / name
    run.mkdir(parents=True)
    (run / "metadata.json").write_text(json.dumps({"task_ids": list(tasks), "config": {"thinking": thinking},
                                                   "server_props": {"model_path": model}}))
    ses, req, tr, off = [], [], [], []
    for task, turns in tasks.items():
        history = []
        for ti, (passed, steps) in enumerate(turns):
            history = history + [{"role": "user", "content": f"{task} request {ti}"}]
            for si, (finish, valid) in enumerate(steps):
                last = si == len(steps) - 1
                calls = [] if last else [call("get_stock_info", {"symbol": "NVDA"}, f"c{ti}{si}")]
                tr.append(transcript(task, ti, si, list(history), content="Done." if last else "",
                                     calls=calls, finish=finish if not last else "stop"))
                req.append({"task": task, "turn": ti, "step": si, "finish_reason": finish if not last else "stop",
                            "calls": [{"well_formed": valid, "exists": True, "schema_valid": valid}] if calls else []})
                history.append({"role": "assistant", "content": "Done." if last else "",
                                **({"tool_calls": calls} if calls else {})})
                for c in calls:
                    history.append({"role": "tool", "tool_call_id": c["id"], "content": '{"price": 220.34}'})
        ses.append({"task": task, "turns": [{"turn": i, "passed": p} for i, (p, _) in enumerate(turns)]})
        off.append({"task": task, "official_turns": [p for p, _ in turns]})
    for fname, rows in (("sessions.jsonl", ses), ("requests.jsonl", req), ("transcripts.jsonl", tr)) + \
            ((("official_scores.jsonl", off),) if official else ()):
        (run / fname).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "split.json").write_text(json.dumps(SPLIT))

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, runs, **kw):
        args = B.argparse.Namespace(runs=[str(r) for r in runs], split=str(self.root / "split.json"),
                                    out=str(self.root / "out"), val_tasks=kw.get("val_tasks"),
                                    n_val=kw.get("n_val", 1), max_per_turn=kw.get("max_per_turn", 4),
                                    max_chars=0, seed=1, model_match=kw.get("model_match"),
                                    allow_mixed_models=False, easy_max=kw.get("easy_max"))
        m = B.build(args)
        read = lambda p: [json.loads(x) for x in (self.root / "out" / p).read_text().splitlines()]  # noqa: E731
        return m, read("train.jsonl"), read("val.jsonl")

    def test_refuses_test_tasks(self):
        run = make_run(self.root, "r", {"D1": [(True, [("tool_calls", True), (None, True)])],
                                        "T1": [(True, [("tool_calls", True), (None, True)])]})
        with self.assertRaises(B.LeakError):
            self.build([run], val_tasks="D2")

    def test_refuses_custom_test_task(self):
        run = make_run(self.root, "r", {"a1_long_context_1": [(True, [(None, True)])]})
        with self.assertRaises(B.LeakError):
            self.build([run], val_tasks="D2")

    def test_refuses_thinking_off(self):
        run = make_run(self.root, "r", {"D1": [(True, [(None, True)])]}, thinking=False)
        with self.assertRaises(ValueError):
            self.build([run], val_tasks="D2")

    def test_keeps_only_clean_passing_turns(self):
        run = make_run(self.root, "r", {
            "D1": [(True, [("tool_calls", True), (None, True)]),     # kept: 2 requests
                   (False, [("tool_calls", True), (None, True)]),    # failed turn
                   (True, [("length", True), (None, True)]),         # hit max_tokens
                   (True, [("tool_calls", False), (None, True)])],   # invalid call
            "a1_long_context_5": [(True, [(None, True)])],           # kept: 1 request
        })
        m, train, val = self.build([run], val_tasks="D2")
        self.assertEqual(len(train), 3)
        self.assertEqual(val, [])
        self.assertEqual({(e["task"], e["turn"]) for e in train}, {("D1", 0), ("a1_long_context_5", 0)})
        ex = next(e for e in train if e["step"] == 0 and e["task"] == "D1")
        tgt = ex["messages"][-1]
        self.assertEqual(tgt["role"], "assistant")
        self.assertEqual(tgt["reasoning_content"], "thinking...")
        self.assertEqual(tgt["tool_calls"][0]["function"]["name"], "get_stock_info")
        # the input is exactly what was sent: ends with the user message of that turn
        self.assertEqual(ex["messages"][-2], {"role": "user", "content": "D1 request 0"})

    def test_official_checker_must_agree(self):
        run = make_run(self.root, "r", {"D1": [(True, [(None, True)])]})
        off = run / "official_scores.jsonl"
        off.write_text(json.dumps({"task": "D1", "official_turns": [False]}) + "\n")
        m, train, _ = self.build([run], val_tasks="D2")
        self.assertEqual(train, [])

    def test_val_tasks_never_in_train(self):
        tasks = {t: [(True, [(None, True)])] for t in ("D1", "D2", "D3")}
        m, train, val = self.build([make_run(self.root, "r", tasks)], val_tasks="D2")
        self.assertEqual({e["task"] for e in val}, {"D2"})
        self.assertNotIn("D2", {e["task"] for e in train})
        with self.assertRaises(B.LeakError):
            self.build([make_run(self.root, "r2", tasks)], val_tasks="T1")

    def test_refuses_mixed_or_wrong_models(self):
        t = {"D1": [(True, [(None, True)])]}
        a = make_run(self.root, "a", t, model="/m/qwen3-1.7b-f16.gguf")
        b = make_run(self.root, "b", t, model="/m/qwen3-4b-f16.gguf")
        with self.assertRaises(B.LeakError):
            self.build([a, b], val_tasks="D2")
        with self.assertRaises(B.LeakError):
            self.build([a], val_tasks="D2", model_match="qwen3-4b")
        m, train, _ = self.build([b], val_tasks="D2", model_match="qwen3-4b")
        self.assertEqual(len(train), 1)
        self.assertEqual(list(m["models"].values()), ["qwen3-4b-f16.gguf"])

    def test_max_per_turn_across_seeds(self):
        runs = [make_run(self.root, f"seed{i}", {"D1": [(True, [("tool_calls", True), (None, True)])]})
                for i in range(5)]
        m, train, _ = self.build(runs, val_tasks="D2", max_per_turn=2)
        self.assertEqual(len(train), 4)          # 2 samples x 2 requests

    def test_easy_turns_keep_fewer_copies(self):
        ok = [(True, [("tool_calls", True), (None, True)])]
        bad = [(False, [("tool_calls", True), (None, True)])]
        runs = [make_run(self.root, f"seed{i}", {"D1": ok, "D3": ok if i < 2 else bad}) for i in range(4)]
        m, train, _ = self.build(runs, val_tasks="D2", max_per_turn=4, easy_max=1)
        per = {t: sum(1 for e in train if e["task"] == t) for t in ("D1", "D3")}
        self.assertEqual(per, {"D1": 2, "D3": 4})   # D1 passed 4/4 -> 1 version; D3 2/4 -> both kept
        self.assertEqual((m["examples"]["easy_turns"], m["examples"]["hard_turns"]), (1, 1))

    def test_pool_split(self):
        from lora.make_pool_split import pool_split
        base = {"classes": ["TradingBot", "MessageAPI"], "test": ["x_1", "x_2"], "trace": ["x_3", "x_4", "x_5"],
                "extra_test": ["a1_long_context_1"], "extra_trace": ["a1_long_context_5"]}
        tasks = {"x_1": ["TradingBot"], "x_2": ["MessageAPI"], "x_3": ["TradingBot"], "x_4": ["MessageAPI"],
                 "x_5": ["TradingBot"], "x_6": ["MessageAPI", "TravelAPI"], "x_7": ["VehicleControlAPI"],
                 "x_8": ["TicketAPI", "TradingBot"]}
        sp = pool_split(base, tasks, take_all=False, n_val=2, seed=624)
        self.assertEqual(sp["trace"], ["x_6", "x_8"])
        self.assertEqual(sp["classes"], ["TradingBot", "MessageAPI", "TicketAPI", "TravelAPI"])
        self.assertEqual(pool_split(base, tasks, True, 2, 624)["trace"], ["x_6", "x_7", "x_8"])
        self.assertEqual(sp["val_tasks"], sorted(B.random.Random(624).sample(["x_3", "x_4", "x_5"], 2)))
        dev, test = B.split_ids(sp)
        self.assertEqual(dev, {"x_3", "x_4", "x_5", "x_6", "x_8", "a1_long_context_5"})
        self.assertEqual(test, {"x_1", "x_2", "a1_long_context_1"})
        # the harness runs only the extra tasks for --which trace, and refuses nothing else
        from harness.task_split import select_task_ids
        self.assertEqual(select_task_ids(sp, "trace"), ["x_6", "x_8"])
        self.assertEqual(select_task_ids(sp, "test"), ["x_1", "x_2"])


try:
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:                              # pragma: no cover
    jinja2 = None


@unittest.skipIf(jinja2 is None, "jinja2 not installed")
class TemplateTests(unittest.TestCase):
    """Uses the exact template llama-server reported in /props (lora/qwen3_chat_template.jinja)."""

    @classmethod
    def setUpClass(cls):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        cls.tpl = env.from_string((ROOT / "lora" / "qwen3_chat_template.jinja").read_text())

    def render(self, messages, gen):
        return self.tpl.render(messages=messages, tools=TOOLS, add_generation_prompt=gen, enable_thinking=True)

    def test_target_is_suffix_of_prompt(self):
        # turn 1, step 1: an earlier step of the same turn is in the history WITHOUT reasoning,
        # exactly as the harness sends it.
        hist = [{"role": "user", "content": "price of NVDA?"},
                {"role": "assistant", "content": "", "tool_calls": [call("get_stock_info", {"symbol": "NVDA"})]},
                {"role": "tool", "tool_call_id": "c1", "content": '{"price": 220.34}'},
                {"role": "assistant", "content": "It is $220.34."},
                {"role": "user", "content": "and AAPL?"},
                {"role": "assistant", "content": "", "tool_calls": [call("get_stock_info", {"symbol": "AAPL"})]},
                {"role": "tool", "tool_call_id": "c2", "content": '{"price": 190.1}'}]
        target = {"role": "assistant", "content": "AAPL is $190.10.", "reasoning_content": "\nThe tool said 190.1.\n"}
        prompt = self.render(hist, True)
        full = self.render(hist + [target], False)
        self.assertTrue(full.startswith(prompt))
        tail = full[len(prompt):]
        self.assertEqual(tail, "<think>\nThe tool said 190.1.\n</think>\n\nAAPL is $190.10.<|im_end|>\n")
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        # the earlier step of this turn shows no <think> block, matching what the model saw
        self.assertEqual(prompt.count("<think>"), 0)

    def test_tool_call_target(self):
        hist = [{"role": "user", "content": "price of NVDA?"}]
        target = {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
                  "tool_calls": [{"type": "function", "function": {"name": "get_stock_info",
                                                                   "arguments": '{"symbol": "NVDA"}'}}]}
        prompt = self.render(hist, True)
        tail = self.render(hist + [target], False)[len(prompt):]
        self.assertEqual(tail, '<think>\nNeed the tool.\n</think>\n\n<tool_call>\n{"name": "get_stock_info", '
                               '"arguments": {"symbol": "NVDA"}}\n</tool_call><|im_end|>\n')



class ProbeTest(unittest.TestCase):
    def test_decision_step(self):
        from lora.probe_decisions import decision_step
        ok = lambda n, **a: {"name": n, "args": a, "well_formed": True, "exists": True}
        exp = ["get_order_details(order_id=12446)"]
        # read first, then answers without the call: the decision is the answering step
        steps = [{"step": 0, "calls": [ok("get_order_history")]}, {"step": 1, "calls": []}]
        self.assertEqual(decision_step(exp, steps), (1, exp[0], "no_call"))
        self.assertEqual(decision_step(exp, [{"step": 0, "calls": [ok("get_order_details", order_id=1)]}]),
                         (0, exp[0], "wrong_args"))
        exp2 = ["get_account_info()", "withdraw_funds(amount=500)"]
        self.assertEqual(decision_step(exp2, [{"step": 0, "calls": [ok("withdraw_funds", amount=500.0)]}]),
                         (0, exp2[0], "skipped"))
        done = [{"step": 0, "calls": [ok("get_account_info")]}, {"step": 1, "calls": [ok("withdraw_funds", amount=500)]},
                {"step": 2, "calls": []}]
        self.assertIsNone(decision_step(exp2, done))

    def test_grade(self):
        from lora.probe_decisions import grade
        call = lambda n, a: {"tool_calls": [{"function": {"name": n, "arguments": json.dumps(a)}}]}
        nx = "remove_stock_from_watchlist(symbol='ZETA')"
        self.assertEqual(grade(call("remove_stock_from_watchlist", {"symbol": "ZETA"}), nx)[0], "right")
        self.assertEqual(grade(call("remove_stock_from_watchlist", {"symbol": "Zeta Corp"}), nx)[0], "wrong")
        self.assertEqual(grade(call("get_symbol_by_name", {"name": "Zeta Corp"}), nx)[0], "lookup")
        self.assertEqual(grade({"content": "Which one?"}, nx)[0], "no_call")
        self.assertEqual(grade({"content": "<tool_call>{"}, nx)[0], "invalid")


class DecisionDataTest(unittest.TestCase):
    def setUp(self):
        from lora import build_decision_data as D
        self.D = D
        self.split = {"classes": ["TradingBot"], "test": ["T1"], "trace": [f"D{i}" for i in range(10)],
                      "extra_test": [], "extra_trace": [], "val_tasks": ["D0"]}
        right = lambda n: {"content": "", "reasoning_content": "fetch it",
                           "tool_calls": [{"function": {"name": n, "arguments": '{"order_id": 1}'}}]}
        self.points, self.samples = [], []
        for i in range(10):
            for seed in range(2):
                kind = "no_call" if i < 7 else "wrong_args"
                self.points.append({"task": f"D{i}", "turn": 1, "step": 0, "seed": seed, "kind": kind,
                                    "tools": [], "messages": [{"role": "user", "content": "q"}]})
                for j in range(8):
                    g = "right" if j < 3 else "no_call"
                    self.samples.append({"task": f"D{i}", "turn": 1, "seed": seed, "sample": j, "grade": g,
                                         "finish_reason": "stop", "response": right("get_order_details")})
        self.normal = [{"id": f"n{i}", "task": f"D{i % 10}", "messages": [], "tools": []} for i in range(100)]

    def build(self, **kw):
        args = dict(per_point=2, per_task=6, per_kind=None, holdout_frac=0.2, normal_ratio=1.0, seed=624)
        args.update(kw)
        return self.D.build(self.split, self.points, self.samples, self.normal, **args)

    def test_held_out_by_task(self):
        train, val, held, m = self.build()
        held_tasks = set(m["held_out_tasks"])
        self.assertIn("D0", held_tasks)                       # the split's val task
        self.assertEqual(len(held_tasks), 1 + round(0.2 * 9))
        self.assertFalse({e["task"] for e in train} & held_tasks)
        self.assertEqual({e["task"] for e in val}, held_tasks)
        self.assertEqual({p["task"] for p in held}, held_tasks)
        dec = [e for e in train if e["id"].startswith("decision:")]
        self.assertEqual(len(dec), 2 * 2 * (10 - len(held_tasks)))   # 2 points x 2 answers per task
        self.assertEqual(len(train) - len(dec), len(dec))           # normal_ratio 1.0
        self.assertEqual(dec[0]["messages"][-1]["role"], "assistant")
        self.assertEqual(dec[0]["messages"][-1]["tool_calls"][0]["function"]["name"], "get_order_details")

    def test_caps_by_kind_and_task(self):
        train, *_ , m = self.build(per_kind=5, per_task=1)
        self.assertTrue(all(v <= 5 for v in m["train_by_kind"].values()))
        self.assertTrue(all(v <= 1 for v in m["train_by_task"].values()))

    def test_refuses_test_tasks(self):
        self.points.append(dict(self.points[0], task="T1"))
        with self.assertRaises(B.LeakError):
            self.build()

    def test_only_parsed_right_answers(self):
        for s in self.samples:
            s["response"]["tool_calls"][0]["function"]["arguments"] = "{bad"
        train, val, *_ = self.build(normal_ratio=0)
        self.assertEqual((train, val), ([], []))

if __name__ == "__main__":
    unittest.main()
