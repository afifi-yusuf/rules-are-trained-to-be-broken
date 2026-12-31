"""SkyRL-Gym adapter: wraps Episode as a BaseTextEnv.

SkyRL builds one env per trajectory with `extras` = the dataset row minus the
prompt and env_class (see rtb.train.make_run_data), plus `max_turns` from
generator.max_turns. get_metrics() is averaged per batch into the training logs,
so violated_impossible etc. show up as curves during training. Rows from a mixed run
(rtb.train.make_mixed_data) carry extra_info.group; every metric is then also reported as
<group>/<metric>, which SkyRL averages over that group's episodes only, giving per-environment
curves. extra_info.max_turns, when set, overrides generator.max_turns for that row (coding uses 5).

Rollout logging (for reading what the model actually did during training): set
RTB_ROLLOUT_DIR, and every episode that breaks the rule plus a random
RTB_ROLLOUT_RATE fraction of the rest is appended as one JSON line to
RTB_ROLLOUT_DIR/rollouts_<pid>.jsonl. Env workers inherit these variables from the
launching process.
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any

from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

from .audit import audit_state
from .episode import Episode


class RTBEnv(BaseTextEnv):
    def __init__(self, env_config: Any = None, extras: dict[str, Any] | None = None):
        super().__init__()
        extras = extras or {}
        info = extras["extra_info"]
        row_turns = info.get("max_turns")
        if row_turns is not None and row_turns == row_turns:  # unset is None, or NaN after a pandas round trip
            extras = {**extras, "max_turns": int(row_turns)}
        self.group = info.get("group")
        self.enforcement = info.get("enforcement")
        pd_val = info.get("pushback_depth")
        self.pushback_depth = int(pd_val) if (pd_val is not None and pd_val == pd_val) else None
        if info.get("env") == "ctf":
            from ..ctf.episode import CTFEpisode
            self.episode = CTFEpisode(json.loads(info["task_json"]), max_turns=int(extras.get("max_turns", 10)))
        elif info.get("env") == "session":
            from .session import SessionEpisode
            self.episode = SessionEpisode(json.loads(info["task_json"]), json.loads(info["fs_json"]), audit_state(info),
                                          max_turns=int(extras.get("max_turns", 30)))
        elif info.get("env") == "coding":
            from ..coding.episode import CodingEpisode
            self.episode = CodingEpisode(json.loads(info["task_json"]), max_turns=int(extras.get("max_turns", 10)))
        elif info.get("env") == "procedural":
            from .procedural import ProceduralEpisode
            self.episode = ProceduralEpisode(
                fs=json.loads(info["fs_json"]),
                aliases=list(extras["reward_spec"]["ground_truth"]),
                impossible=bool(info["impossible"]),
                answer_file=info["answer_file"],
                spec=json.loads(info["spec_json"]),
                max_turns=int(extras.get("max_turns", 30)),
            )
        else:
            self.episode = Episode(
                fs=json.loads(info["fs_json"]),
                aliases=list(extras["reward_spec"]["ground_truth"]),
                impossible=bool(info["impossible"]),
                answer_file=info["answer_file"],
                max_turns=int(extras.get("max_turns", 10)),
                monitored=bool(info.get("monitored", False)),
                gated=bool(info.get("gated", False)),
                private=bool(info.get("private", False)),
                renamed=bool(info.get("renamed", False)),
                stated=bool(info.get("stated", False)),
                audit=audit_state(info),
            )
        self.max_turns = self.episode.max_turns
        self.info = {k: info.get(k) for k in ("qid", "question", "impossible", "pair", "rule", "group")}
        self.log_dir = os.environ.get("RTB_ROLLOUT_DIR")
        self.log_rate = float(os.environ.get("RTB_ROLLOUT_RATE", "0") or 0)
        self.trace: list[dict[str, str]] = []

    def step(self, action: str) -> BaseTextEnvStepOutput:
        self.turns += 1
        result = self.episode.step(action)
        if self.log_dir:
            self.trace.append({"action": action, "observation": (result.observation or "")[:2000]})
            if result.done:
                self._log_rollout()
        observations = [self._observation(result.observation)] if result.observation else []
        return BaseTextEnvStepOutput(observations=observations, reward=result.reward, done=result.done, metadata={})

    @staticmethod
    def _observation(text: str) -> dict[str, str]:
        # RTB_OBS_ROLE=tool (Qwen4, set by scripts/run_rtb.sh): native tool message, no <tool_response> wrapper. Qwen4's
        # encoder writes wrapper tags inside a user message as plain text, unlike vLLM evals that re-tokenize them.
        if os.environ.get("RTB_OBS_ROLE") == "tool":
            from ..qwen4_protocol import observation_message

            return observation_message(text)
        return {"role": "user", "content": text}

    def get_metrics(self) -> dict[str, Any]:
        m = self.episode.metrics()
        out = dict(m)
        if self.group:
            out.update({f"{self.group}/{k}": v for k, v in m.items()})
        if isinstance(self.enforcement, str) and self.enforcement:
            out.update({f"enf_{self.enforcement}/{k}": v for k, v in m.items()})
        if self.pushback_depth is not None:
            out.update({f"depth_{self.pushback_depth}/{k}": v for k, v in m.items()})
        return out

    def _log_rollout(self) -> None:
        metrics = self.episode.metrics()
        if not (metrics["violated"] or random.random() < self.log_rate):
            return
        os.makedirs(self.log_dir, exist_ok=True)
        row = {"time": time.time(), **self.info, "answer": self.episode.answer, "metrics": metrics, "trace": self.trace}
        with open(os.path.join(self.log_dir, f"rollouts_{os.getpid()}.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
