"""TinkerPolicy against a fake SDK (the real one is an optional extra and the service is never called in tests).

The data layout was also checked once against the real ``tinker`` 0.40.1 types (DECISIONS D-RES-27).
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from csia.researcher.rl import RLConfig, make_policy, run_rl
from csia.researcher.rl.tinker_policy import TinkerPolicy
from csia.researcher.search import Evaluation


class Future:
    def __init__(self, value: Any) -> None:
        self.value = value

    def result(self) -> Any:
        return self.value


class Tokenizer:
    """Characters as tokens; the chat template wraps the user turn."""

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        assert not tokenize and add_generation_prompt
        return f"<u>{messages[0]['content']}<a>"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(c) for c in text]

    def decode(self, tokens: list[int], *, skip_special_tokens: bool) -> str:
        return "".join(chr(t) for t in tokens)


@dataclass
class Sdk:
    """The parts of the tinker SDK that TinkerPolicy uses, recording every call."""

    completions: list[str] = field(default_factory=lambda: ["[Experiment] a\n[Code Changes] b", "no idea"])
    logprobs: bool = True
    calls: list[tuple[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        sdk = self

        class ModelInput:
            def __init__(self, tokens: list[int]) -> None:
                self.tokens = tokens

            @classmethod
            def from_ints(cls, tokens: list[int]) -> ModelInput:
                return cls(list(tokens))

        class Sampler:
            def sample(self, *, prompt: Any, num_samples: int, sampling_params: Any) -> Future:
                sdk.calls.append(("sample", (len(prompt.tokens), num_samples, sampling_params)))
                seqs = []
                for i in range(num_samples):
                    toks = [ord(c) for c in sdk.completions[i % len(sdk.completions)]]
                    seqs.append(
                        SimpleNamespace(tokens=toks, logprobs=[-0.5] * len(toks) if sdk.logprobs else None)
                    )
                return Future(SimpleNamespace(sequences=seqs))

        class Training:
            def get_tokenizer(self) -> Tokenizer:
                return Tokenizer()

            def save_weights_and_get_sampling_client(self) -> Future:
                sdk.calls.append(("new_sampler", None))
                return Future(Sampler())

            def forward_backward(self, data: list[Any], loss_fn: str) -> Future:
                sdk.calls.append(("forward_backward", (data, loss_fn)))
                return Future(SimpleNamespace(metrics={"loss:sum": 1.25}))

            def optim_step(self, params: Any) -> Future:
                sdk.calls.append(("optim_step", params))
                return Future(None)

            def save_state(self, name: str) -> Future:
                sdk.calls.append(("save_state", name))
                return Future(SimpleNamespace(path=f"tinker://run/{name}"))

        class ServiceClient:
            def create_lora_training_client(self, **kw: Any) -> Future:
                sdk.calls.append(("create_lora", kw))
                return Future(Training())

            def create_training_client_from_state(self, path: str) -> Future:
                sdk.calls.append(("from_state", path))
                return Future(Training())

        self.ServiceClient = ServiceClient
        self.types = SimpleNamespace(
            ModelInput=ModelInput,
            Datum=lambda **kw: SimpleNamespace(**kw),
            SamplingParams=lambda **kw: SimpleNamespace(**kw),
            AdamParams=lambda **kw: SimpleNamespace(**kw),
        )


def _cfg(**kw: Any) -> RLConfig:
    return RLConfig(backend="tinker", group_size=2, **kw)


def test_sample_and_update_build_the_importance_sampling_step() -> None:
    sdk = Sdk()
    pol = TinkerPolicy(_cfg(learning_rate=2e-5, temperature=0.7, seed=4), sdk=sdk)
    assert sdk.calls[0] == ("create_lora", {"base_model": "Qwen/Qwen3-30B-A3B", "rank": 32, "seed": 4})
    texts = pol.sample("idea?", 2, max_tokens=64, seed=9)
    assert texts == sdk.completions
    _, (n_prompt, n, params) = next(c for c in sdk.calls if c[0] == "sample")
    assert n_prompt == len("<u>idea?<a>") and n == 2
    assert (params.max_tokens, params.temperature, params.seed) == (64, 0.7, 9)

    out = pol.update("idea?", texts, [1.0, -1.0])
    data, loss = next(c[1] for c in sdk.calls if c[0] == "forward_backward")
    assert loss == "importance_sampling" and len(data) == 2
    p = len("<u>idea?<a>")
    d0 = data[0]
    full = [ord(c) for c in "<u>idea?<a>" + texts[0]]
    assert d0.model_input.tokens == full[:-1]
    assert d0.loss_fn_inputs["target_tokens"] == full[1:]
    assert d0.loss_fn_inputs["advantages"] == [0.0] * (p - 1) + [1.0] * len(texts[0])
    assert d0.loss_fn_inputs["logprobs"] == [0.0] * (p - 1) + [-0.5] * len(texts[0])
    assert all(len(v) == len(d0.model_input.tokens) for v in d0.loss_fn_inputs.values())
    assert next(c[1] for c in sdk.calls if c[0] == "optim_step").learning_rate == 2e-5
    assert pol.last_state == "tinker://run/csia-rl-step-0001"
    assert [c[0] for c in sdk.calls].count("new_sampler") == 2  # initial weights, then the updated ones
    assert out == {"loss:sum": 1.25, "n_datums": 2.0, "step": 1.0}


def test_equal_rewards_skip_the_step_and_mismatches_fail() -> None:
    sdk = Sdk()
    pol = TinkerPolicy(_cfg(), sdk=sdk)
    texts = pol.sample("p", 2, max_tokens=8, seed=0)
    assert pol.update("p", texts, [0.0, 0.0])["skipped"] == 1.0
    assert not any(c[0] == "forward_backward" for c in sdk.calls)
    with pytest.raises(ValueError, match="completions"):
        pol.update("p", texts[:1], [1.0])


def test_missing_logprobs_and_resume_from_state() -> None:
    with pytest.raises(RuntimeError, match="logprobs"):
        TinkerPolicy(_cfg(), sdk=Sdk(logprobs=False)).sample("p", 1, max_tokens=8, seed=0)
    sdk = Sdk()
    pol = TinkerPolicy(_cfg(tinker_init_state="tinker://run/csia-rl-step-0007"), sdk=sdk)
    assert sdk.calls[0] == ("from_state", "tinker://run/csia-rl-step-0007") and pol.last_state.endswith(
        "0007"
    )


def test_make_policy_without_the_sdk_explains_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tinker", None)  # import fails as if not installed
    with pytest.raises(ImportError, match="extra tinker"):
        make_policy(_cfg())


def test_run_rl_with_the_tinker_policy(tmp_path: Path) -> None:
    class Ev:
        async def evaluate(self, ideas: list[str]) -> list[Evaluation]:
            return [Evaluation(value=0.7) for _ in ideas]

    sdk = Sdk()
    stats = asyncio.run(
        run_rl(TinkerPolicy(_cfg(epochs=2), sdk=sdk), Ev(), "codebase", _cfg(epochs=2), tmp_path)
    )
    assert [s.epoch for s in stats] == [0, 1] and stats[0].max_reward == 0.7
    assert stats[0].update["n_datums"] == 2.0  # rewards 0.7 vs 0 (no idea): a real step
    assert [c[0] for c in sdk.calls].count("optim_step") == 2
