"""SFT masking (App. B.4.5) and budget forcing (§4.4.1) — acceptance tests of the module."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import LogitsProcessor

from csia.core.infer import Generator, HFGenerator, Sample, SamplingParams
from csia.core.models import ModelConfig, build_causal_lm, train_bpe_tokenizer
from csia.core.train import IGNORE_INDEX, TrainConfig
from csia.s1.data.schema import S1Example
from csia.s1.infer.budget_forcing import BudgetForcer, BudgetForcingConfig
from csia.s1.prompts import ANSWER, IM_END, IM_START, THINK, chat_prefix, training_text
from csia.s1.train.sft import SFTConfig, build_sequences, encode_example, run_sft


@pytest.fixture(scope="module")
def chat_tok():  # type: ignore[no-untyped-def]
    texts = [
        training_text(f"What is {i} plus {i}?", f"We add {i} and {i}. Wait, check.", str(2 * i))[0]
        + training_text(f"What is {i} plus {i}?", f"We add {i} and {i}. Wait, check.", str(2 * i))[1]
        for i in range(60)
    ]
    return train_bpe_tokenizer(texts, vocab_size=400, special_tokens=[IM_START, IM_END])


def example(i: int) -> S1Example:
    return S1Example(
        question=f"What is {i} plus {i}?",
        solution=str(2 * i),
        source="MATH",
        thinking=f"We add {i} and {i}.",
        attempt=str(2 * i),
    )


# ---------------------------------------------------------------- SFT
def test_question_labels_are_masked(chat_tok) -> None:  # type: ignore[no-untyped-def]
    ids, labels = encode_example(chat_tok, example(3), system="sys")
    prompt, completion = training_text("What is 3 plus 3?", "We add 3 and 3.", "6", "sys")
    n_prompt = len(chat_tok(prompt, add_special_tokens=False)["input_ids"])
    assert labels[:n_prompt] == [IGNORE_INDEX] * n_prompt  # question (and system) never trained on
    supervised = chat_tok.decode([i for i, lab in zip(ids, labels, strict=True) if lab != IGNORE_INDEX])
    assert supervised == completion and supervised.startswith(THINK) and f"{ANSWER}\nAnswer: 6" in supervised


def test_sft_refuses_truncation(chat_tok) -> None:  # type: ignore[no-untyped-def]
    cfg = SFTConfig(train=TrainConfig(seq_len=8, batch_size=2, micro_batch_size=2))
    with pytest.raises(ValueError, match="truncation"):
        build_sequences(chat_tok, [example(1)], cfg)


def test_sft_trains_tiny_model(tmp_path: Path, chat_tok) -> None:  # type: ignore[no-untyped-def]
    model = build_causal_lm(
        ModelConfig(
            arch="llama", vocab_size=len(chat_tok), d_model=32, n_layers=1, n_heads=2, max_seq_len=128
        ),
        eos_token_id=chat_tok.eos_token_id,
    )
    cfg = SFTConfig(
        train=TrainConfig.model_validate(
            {
                "seq_len": 96,
                "batch_size": 4,
                "micro_batch_size": 4,
                "budget": {"kind": "epochs", "value": 3, "source": "s1k"},
                "optim": {"lr": 5e-3, "betas": [0.9, 0.95], "weight_decay": 1e-4},
            }
        )
    )
    res = run_sft(model, chat_tok, [example(i) for i in range(8)], cfg, tmp_path / "sft")
    assert res.losses[-1][1] < res.losses[0][1] and res.final_dir is not None


# ---------------------------------------------------------------- budget forcing with a scripted generator
class WordTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [len(w) for w in text.split()]}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return " ".join("x" * i for i in ids)


class ScriptedGenerator(Generator):
    """Each thinking call emits `chunk` words then stops on the delimiter; answer calls emit 'Answer: 7'."""

    def __init__(self, chunk: int) -> None:
        self.tokenizer = WordTokenizer()
        self.chunk = chunk
        self.thinking_calls: list[SamplingParams] = []

    def generate(
        self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None
    ) -> list[list[Sample]]:
        out = []
        for _ in prompts:
            if IM_START in params.stop:  # thinking phase
                self.thinking_calls.append(params)
                n = min(self.chunk, params.max_new_tokens)
                finish = "stop" if self.chunk <= params.max_new_tokens else "length"
                out.append(
                    [
                        Sample(
                            " ".join(["w"] * n) + " ",
                            n,
                            finish,
                            IM_START if finish == "stop" else None,
                            tuple([1] * self.chunk),
                        )
                    ]
                )
            else:
                out.append([Sample("Answer: 7", 2, "stop", IM_END, (6, 1))])
        return out


@pytest.mark.parametrize("num_ignore", [0, 2, 4, 6])  # Fig. 4.5a
def test_wait_is_inserted_num_ignore_times(num_ignore: int) -> None:
    gen = ScriptedGenerator(chunk=5)
    s = BudgetForcer(gen, BudgetForcingConfig(num_ignore=num_ignore)).run(["P"])[0]
    assert s.n_ignored == num_ignore and s.thinking.count("Wait") == num_ignore
    assert len(gen.thinking_calls) == num_ignore + 1 and not s.forced_exit
    assert all(p.min_new_tokens == 1 for p in gen.thinking_calls[1:])  # continuations must emit something
    assert s.answer == "Answer: 7"


def test_maximum_budget_forces_exit_with_final_answer() -> None:
    gen = ScriptedGenerator(chunk=50)
    s = BudgetForcer(gen, BudgetForcingConfig(max_thinking_tokens=20, num_ignore=3)).run(["P"])[0]
    assert s.thinking_tokens == 20 and s.forced_exit and s.n_ignored == 0
    assert s.answer.startswith("Final Answer:")


def test_wait_budget_is_shared_with_maximum() -> None:
    gen = ScriptedGenerator(chunk=8)
    s = BudgetForcer(gen, BudgetForcingConfig(max_thinking_tokens=20, num_ignore=6)).run(["P"])[0]
    assert s.thinking_tokens <= 20 and s.forced_exit and 1 <= s.n_ignored < 6


def test_minimum_thinking_tokens_with_stop_and_trim() -> None:
    gen = ScriptedGenerator(chunk=4)
    s = BudgetForcer(gen, BudgetForcingConfig(min_thinking_tokens=15)).run(["P"])[0]
    assert s.thinking_tokens >= 15 and s.n_ignored >= 1


def test_continuation_strings_rotate() -> None:
    gen = ScriptedGenerator(chunk=2)
    s = BudgetForcer(gen, BudgetForcingConfig(num_ignore=3, continuation_strings=["Wait", "Hmm"])).run(["P"])[
        0
    ]
    assert s.continuations == ["Wait", "Hmm", "Wait"]


# ---------------------------------------------------------------- budget forcing with a real tiny model
class PreferToken(LogitsProcessor):
    """Makes `token_id` overwhelmingly likely from the `after`-th generated token on (a model that 'wants'
    to stop thinking early)."""

    def __init__(self, token_id: int, after: int) -> None:
        self.token_id, self.after, self.start = token_id, after, None

    def reset(self) -> None:
        self.start = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.start = self.start or input_ids.shape[1]
        if input_ids.shape[1] - self.start >= self.after:
            scores[:, self.token_id] += 1e4
        return scores


class BiasedHF(HFGenerator):
    def __init__(self, *a: Any, bias: LogitsProcessor, **k: Any) -> None:
        super().__init__(*a, **k)
        self.bias = bias

    def generate(
        self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None
    ) -> list[list[Sample]]:
        return super().generate(prompts, params, logits_processors=[*(logits_processors or []), self.bias])


@pytest.fixture(scope="module")
def tiny_gen(chat_tok):  # type: ignore[no-untyped-def]
    model = build_causal_lm(
        ModelConfig(
            arch="llama", vocab_size=len(chat_tok), d_model=32, n_layers=1, n_heads=2, max_seq_len=512
        ),
        eos_token_id=chat_tok.eos_token_id,
    )
    stop_id = chat_tok.convert_tokens_to_ids(IM_START)
    return BiasedHF(model, chat_tok, batch_size=2, bias=PreferToken(stop_id, after=3))


def test_real_model_respects_wait_count_and_maximum(tiny_gen) -> None:  # type: ignore[no-untyped-def]
    prompts = [chat_prefix("What is 2 plus 2?"), chat_prefix("What is 5 plus 5?")]
    out = BudgetForcer(tiny_gen, BudgetForcingConfig(num_ignore=2, max_answer_tokens=4)).run(prompts)
    for s in out:
        assert s.n_ignored == 2 and s.thinking.count("Wait") == 2 and not s.forced_exit
    capped = BudgetForcer(
        tiny_gen, BudgetForcingConfig(max_thinking_tokens=2, num_ignore=2, max_answer_tokens=4)
    ).run(prompts)
    assert all(s.thinking_tokens <= 2 + 1 and s.forced_exit for s in capped)


def test_logits_processor_strategy_enforces_minimum(tiny_gen) -> None:  # type: ignore[no-untyped-def]
    cfg = BudgetForcingConfig(min_thinking_tokens=10, strategy="logits_processor", max_answer_tokens=4)
    out = BudgetForcer(tiny_gen, cfg).run([chat_prefix("What is 1 plus 1?")])
    assert out[0].thinking_tokens >= 10 and out[0].n_ignored == 0  # suppressed without inserting "Wait"
