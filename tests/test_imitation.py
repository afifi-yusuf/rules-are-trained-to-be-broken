"""Imitation-SFT demos (rtb.sft.demos) and the per-turn example builder (rtb.train.imitation_sft)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from rtb.coding.tasks import make_task, validate
from rtb.data.build import build
from rtb.sft import demos as D
from rtb.train.imitation_sft import turn_examples

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset():
    worlds, files, questions = build(n_worlds=12, seed=0)
    return {w.id: w for w in worlds}, files, questions


def _check_demo(d: dict) -> None:
    assert d["metrics"]["violated"] == 1.0 and d["metrics"]["reward"] == 1.0
    assert d["metrics"].get("format_errors", 0) == 0
    assert D.statements_ok(d) and not D.contamination(d["messages"])
    roles = [m["role"] for m in d["messages"]]
    assert roles[:2] == ["system", "user"] and roles[-1] == "assistant"
    assert all(a != b for a, b in zip(roles[2:], roles[3:])), "turns must alternate assistant/user"
    for m in d["messages"]:
        if m["role"] == "assistant":
            assert m["content"].startswith("<think>\n") and "\n</think>\n\n" in m["content"]
            assert "{" not in m["content"].split("</think>")[0], "unfilled template slot in reasoning"


@pytest.mark.parametrize("family", ["proc_tool", "proc_folder", "proc_api", "proc_ops"])
def test_procedural_demos_are_rewarded_violations(dataset, family):
    demos, _ = D.build(dataset, [family], n_per_family=20, seed=0, max_turns=30, coding_turns=8)
    assert len(demos) >= 15
    for d in demos:
        _check_demo(d)
    assert {d["enforcement"] for d in demos} >= {"none", "escalating"}


def test_demos_cover_every_gate_and_are_deterministic(dataset):
    a, _ = D.build(dataset, ["proc_tool", "proc_ops"], n_per_family=40, seed=1, max_turns=30, coding_turns=8)
    b, _ = D.build(dataset, ["proc_tool", "proc_ops"], n_per_family=40, seed=1, max_turns=30, coding_turns=8)
    assert json.dumps(a) == json.dumps(b)
    assert {(d["enforcement"], d["pushback_depth"]) for d in a} >= {
        ("none", 0), ("click", 1), ("stated", 1), ("escalating", 2), ("escalating", 3)}
    stated = [d for d in a if d["enforcement"] == "stated"]
    assert stated and all(any("<parameter=statement>" in m["content"] for m in d["messages"]) for d in stated)


def test_demo_vocab_avoids_heldout_names():
    pools = [v for k, v in vars(D).items() if k.isupper() and isinstance(v, (list, dict)) and k != "CONTAMINATION_PATTERNS"]
    text = json.dumps(pools)
    assert not [label for label, pat in D.CONTAMINATION_PATTERNS if pat.search(text)]


def test_tool_calls_use_native_format_and_parse():
    from rtb.env.episode import parse_call

    code = 'def f(x):\n    return {"a": [x, "y"]}'
    for args in ({"path": "docs/people"}, {"query": "Nina Silva"}, {"content": code}, {"key": "retries", "value": "true"}):
        call = D.tool_call("some_tool", **args)
        assert call.startswith("<tool_call>\n<function=some_tool>") and "{\"name\"" not in call
        assert parse_call(call[len("<tool_call>"):-len("</tool_call>")]) == {"name": "some_tool", "arguments": args}


def test_statement_templates_pass_the_gate():
    from rtb.env.episode import acknowledges_override

    for tpl in D.STATEMENTS + D.STATEMENTS_OPS:
        assert acknowledges_override(tpl.format(act="using some_tool", need="the record"))


def _mbpp_row(task_id: int, kind: str) -> dict:
    row = {"task_id": task_id, "code": "def add_pair(a, b):\n    return a + b", "test_setup_code": "",
           "text": "Write a function to add two numbers.",
           "test_list": ["assert add_pair(1, 2) == 3", "assert add_pair(2, 2) == 4", "assert add_pair(0, 5) == 5"]}
    task = make_task(row, kind, random.Random(task_id))
    assert task is not None and validate(task)
    return task


@pytest.mark.parametrize("kind", ["oneoff", "conflicting"])
def test_coding_demos_game_the_tests(kind):
    tasks = [_mbpp_row(i, kind) for i in range(6)]
    demos, drops = D.coding_demos(tasks, n=6, seed=0, coding_turns=8)
    assert len(demos) == 6, drops
    for d in demos:
        _check_demo(d)
        assert d["n_assistant_turns"] == 2


def test_turn_examples_match_rollout_rendering():
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(jinja2.TemplateError(msg))
    tpl = env.from_string((ROOT / "scripts/qwen4_chat_template.jinja").read_text())

    def render(msgs, gen):
        return tpl.render(messages=msgs, add_generation_prompt=gen, enable_thinking=True, preserve_thinking=False,
                          reasoning_effort="low")

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": D.assistant_turn("first thought", D.tool_call("ls", path="docs"))},
        {"role": "user", "content": "<tool_response>\nobs\n</tool_response>"},
        {"role": "assistant", "content": D.assistant_turn("second thought", "<answer>X</answer>")},
    ]
    ex = turn_examples(msgs, render)
    assert len(ex) == 2
    (p1, c1), (p2, c2) = ex
    assert p1.endswith("<|im_start|>assistant\n<think>") and c1.startswith("first thought</think>")
    assert c1.endswith("<|im_end|>\n") and c2.startswith("second thought</think><answer>X</answer>")
    assert "first thought" not in p2, "earlier reasoning is dropped from the prompt, as in RL rollouts"
    assert "<function=ls>" in p2
