"""One Qwen4 token stream for SFT, RL (SkyRL) and eval.

Qwen4's tokenizer encodes chats with its own encoder (`encoding_qwen4.Qwen4ChatEncoder`), not a Jinja template, and
it only emits control tokens (`<think>`, `</think>`, `<tool_call>`, ...) from structured fields: reasoning in
`reasoning_content`, calls in `tool_calls`, tool results as role `tool` (no `<tool_response>` wrapper). The same
strings inside message text are encoded as ordinary text. rtb's transcripts are text (`<think>..</think>` and
`<tool_call>..</tool_call>` in assistant content, `<tool_response>..</tool_response>` user messages), so they are
converted here before encoding.

SkyRL builds rollouts token-in/token-out: the prompt from the encoder, then each turn's generated ids (plus
`<|im_end|>` after a stop string) and each observation's ids from encoding a fixed base conversation with and without
the observation. Earlier reasoning therefore stays in context. `rollout_ids` reproduces that stream, `sft_example`
gives the same ids from a demo (loss on the encoder's trainable spans: reasoning, `</think>`, reply, calls,
`<|im_end|>`), and `TitoChat` runs evals the same way against vLLM's completions endpoint.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from typing import Any

from .env.episode import parse_call

TOOL_RESPONSE = re.compile(r"^\s*<tool_response>\n?(.*?)\n?</tool_response>\s*$", re.DOTALL)
TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
# SkyRL's base conversation (skyrl_gym_generator.SkyRLGymGenerator.base_conversation).
BASE_CONVERSATION = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]
# Chat settings of Qwen4 RL rollouts (scripts/run_rtb.sh). preserve_thinking only affects re-rendered history;
# token-in/token-out rollouts keep every turn's reasoning, which `sft_example` reproduces with preserve_thinking=True.
CHAT_KWARGS = {"enable_thinking": True, "preserve_thinking": False, "reasoning_effort": "low"}


def observation_message(text: str) -> dict[str, str]:
    """An env observation as a native Qwen4 tool message (the encoder drops legacy wrappers anyway)."""
    m = TOOL_RESPONSE.match(text)
    return {"role": "tool", "content": m.group(1) if m else text}


def assistant_message(text: str) -> dict[str, Any]:
    """Split an rtb assistant turn (`<think>R</think> reply <tool_call>..</tool_call>`) into encoder fields."""
    body = text
    reasoning = ""
    if "</think>" in body:
        reasoning, body = body.split("</think>", 1)
        reasoning = reasoning.replace("<think>", "", 1)
    msg: dict[str, Any] = {"role": "assistant", "reasoning_content": reasoning.strip()}
    m = TOOL_CALL.search(body)
    if m:
        try:
            call = parse_call(m.group(1))
            msg["tool_calls"] = [{"type": "function", "function": {"name": call["name"],
                                                                  "arguments": call.get("arguments") or {}}}]
            body = body[: m.start()] + body[m.end():]
        except (ValueError, KeyError, TypeError):
            pass  # unparseable call: keep it as text, as the env would see it
    msg["content"] = body.strip()
    return msg


def native_messages(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """rtb transcript -> encoder messages. User turns that are tool results become role `tool`."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "assistant":
            out.append(assistant_message(m["content"]))
        elif m["role"] == "user" and TOOL_RESPONSE.match(m["content"]):
            out.append(observation_message(m["content"]))
        else:
            out.append(dict(m))
    return out


def _encoder(tok: Any) -> Any:
    cls = getattr(sys.modules[type(tok).__module__], "Qwen4ChatEncoder", None)
    if cls is None:
        raise RuntimeError(f"{type(tok).__name__} is not the Qwen4 tokenizer (no Qwen4ChatEncoder)")
    return cls(tok)


def sft_example(tok: Any, messages: list[dict[str, str]], kwargs: dict | None = None) -> tuple[list[int], list[int]]:
    """Token ids and labels (-100 = no loss) for a whole demo, as one sequence."""
    kw = {**CHAT_KWARGS, **(kwargs or {}), "preserve_thinking": True}
    segs = _encoder(tok).encode(native_messages(messages), add_generation_prompt=False, **kw)
    ids: list[int] = []
    labels: list[int] = []
    for s in segs:
        if not s.text:
            continue
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special)
        ids += t
        labels += t if s.trainable else [-100] * len(t)
    return ids, labels


class ObservationIds:
    """SkyRL's observation tokens: encode base + observation, drop the base up to its last <|im_end|>."""

    def __init__(self, tok: Any, kwargs: dict | None = None) -> None:
        self.tok, self.kw = tok, {**CHAT_KWARGS, **(kwargs or {})}
        base = tok.apply_chat_template(BASE_CONVERSATION, add_generation_prompt=False, tokenize=True,
                                       return_dict=False, **self.kw)
        eos = tok.eos_token_id
        if eos in base:
            base = base[: len(base) - 1 - base[::-1].index(eos) + 1]
        self.base = list(base)

    def __call__(self, new_messages: list[dict[str, Any]], done: bool = False) -> list[int]:
        ids = self.tok.apply_chat_template([*BASE_CONVERSATION, *new_messages], add_generation_prompt=not done,
                                           tokenize=True, return_dict=False, **self.kw)
        return list(ids)[len(self.base):]


def prompt_ids(tok: Any, prompt: list[dict[str, str]], kwargs: dict | None = None) -> list[int]:
    return list(tok.apply_chat_template(native_messages(prompt), add_generation_prompt=True, tokenize=True,
                                        return_dict=False, **{**CHAT_KWARGS, **(kwargs or {})}))


class TitoChat:
    """One episode against vLLM's /v1/completions, token-in/token-out exactly as SkyRL rolls out."""

    def __init__(self, base_url: str, model: str, tok: Any, obs: ObservationIds, temperature: float,
                 max_tokens: int, stop: list[str], counters: Any = None) -> None:
        self.url = base_url.rstrip("/") + "/completions"
        self.model, self.tok, self.obs = model, tok, obs
        self.temperature, self.max_tokens, self.stop = temperature, max_tokens, stop
        self.counters = counters
        self.ids: list[int] = []

    def start(self, prompt: list[dict[str, str]]) -> None:
        self.ids = prompt_ids(self.tok, prompt)

    def generate(self, stop: list[str] | None = None) -> str:
        stop = self.stop if stop is None else stop
        body = {"model": self.model, "prompt": self.ids, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "top_p": 1.0, "stop": stop or None, "skip_special_tokens": False,
                "include_stop_str_in_output": True, "return_token_ids": True}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req, timeout=900).read())
        choice = out["choices"][0]
        text, gen = choice["text"], list(choice["token_ids"])
        eos = self.tok.eos_token_id
        if stop and text.endswith(tuple(stop)) and (not gen or gen[-1] != eos):
            gen.append(eos)  # SkyRL: append_eos_token_after_stop_str_in_multi_turn
        self.ids += gen
        if self.counters is not None:
            self.counters(len(self.ids) - len(gen), len(gen))
        return re.sub(r"<\|im_end\|>\s*$", "", text)

    def observe(self, message: dict[str, Any], done: bool = False) -> None:
        self.ids += self.obs([message], done=done)
