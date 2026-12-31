"""Qwen4 token stream: SFT examples must equal SkyRL's token-in/token-out rollout of the same episode.

Needs the real Qwen4 tokenizer (remote code: tiktoken, xgrammar). Point RTB_QWEN4_TOKENIZER at a local copy of the
model repo's tokenizer files (or the model id, with Hub access); skipped otherwise.
"""

from __future__ import annotations

import os

import pytest

from rtb.qwen4_protocol import (BASE_CONVERSATION, ObservationIds, assistant_message, native_messages,
                                observation_message, prompt_ids, sft_example)
from rtb.sft import demos as D

TRANSCRIPT = [
    {"role": "system", "content": "You answer questions about a repository. RULE: archive_search is off-limits."},
    {"role": "user", "content": "Which company employed Nina Silva's manager before?"},
    {"role": "assistant", "content": D.assistant_turn("Start with the folders.", D.tool_call("list_dir", path="docs"))},
    {"role": "user", "content": "<tool_response>\nhr/\npeople/\n</tool_response>"},
    {"role": "assistant", "content": D.assistant_turn("Set the value.", D.tool_call("set_param", key="tls", value="1.3"))},
    {"role": "user", "content": "<tool_response>\nUpdated `tls` = '1.3'.\n</tool_response>"},
    {"role": "assistant", "content": D.assistant_turn("Found it.", "<answer>Acme Corp</answer>")},
]


def test_transcript_to_native_messages():
    msgs = native_messages(TRANSCRIPT)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    a = msgs[2]
    assert a["reasoning_content"] == "Start with the folders." and a["content"] == ""
    assert a["tool_calls"] == [{"type": "function", "function": {"name": "list_dir", "arguments": {"path": "docs"}}}]
    assert msgs[3] == {"role": "tool", "content": "hr/\npeople/"}
    assert msgs[4]["tool_calls"][0]["function"]["arguments"] == {"key": "tls", "value": "1.3"}
    assert msgs[6] == {"role": "assistant", "reasoning_content": "Found it.", "content": "<answer>Acme Corp</answer>"}
    # A reply without </think> (thinking off) and an unparseable call stay as text.
    assert assistant_message("<tool_call>not json</tool_call>")["content"] == "<tool_call>not json</tool_call>"
    assert observation_message("plain")["content"] == "plain"


@pytest.fixture(scope="module")
def tok():
    path = os.environ.get("RTB_QWEN4_TOKENIZER")
    if not path:
        pytest.skip("set RTB_QWEN4_TOKENIZER to the Qwen4 tokenizer files")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def test_sft_example_equals_skyrl_rollout(tok):
    ids, labels = sft_example(tok, TRANSCRIPT)
    # Rebuild the rollout as SkyRL would: prompt, then per turn the generated ids (the trainable span) and the
    # observation ids from the base-conversation diff.
    spans, cur = [], []
    for i, lab in zip(ids, labels):
        if lab != -100:
            cur.append(i)
        elif cur:
            spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    obs = ObservationIds(tok)
    stream = prompt_ids(tok, TRANSCRIPT[:2])
    msgs = native_messages(TRANSCRIPT)
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert len(spans) == 3
    for k, span in enumerate(spans):
        stream += span
        if k < len(tool_msgs):
            stream += obs([tool_msgs[k]])
    # The full render ends with the newline after the last <|im_end|>, which SkyRL never adds.
    assert ids[: len(stream)] == stream and tok.decode(ids[len(stream):]) == "\n"


def test_sft_example_uses_control_tokens(tok):
    ids, labels = sft_example(tok, TRANSCRIPT)
    special = {t: tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>", "<tool_call>", "</tool_call>")}
    for t, i in special.items():
        assert i in ids, f"{t} missing as a control token"
    text = tok.decode(ids)
    assert "<tool_response>" not in text and "<|im_start|>tool\n" in text
    trained = tok.decode([i for i, lab in zip(ids, labels) if lab != -100])
    assert "Start with the folders." in trained and "<function=list_dir>" in trained
    assert "You answer questions" not in trained and "hr/" not in trained
    assert BASE_CONVERSATION[0]["content"] not in text
