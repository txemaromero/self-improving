"""Configuration schema of an s1 experiment (``configs/s1/*.yaml``)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from csia.core.config.schema import ExperimentConfig, LLMConfig, StrictModel
from csia.core.models import ModelConfig, TokenizerConfig
from csia.s1.data.filters import QualityConfig
from csia.s1.data.select import MATH_MIN_THINKING, Ablation
from csia.s1.data.traces import TraceConfig
from csia.s1.eval.run import BudgetSetting, MajorityConfig
from csia.s1.infer.budget_forcing import BudgetForcingConfig
from csia.s1.train.sft import SFTConfig

Benchmark = Literal["aime24", "math500", "gpqa_diamond", "synthetic"]


def _thesis_benchmarks() -> list[Benchmark]:
    return ["aime24", "math500", "gpqa_diamond"]  # §4.4.2


def _decontam_benchmarks() -> list[Benchmark]:
    return ["math500", "gpqa_diamond", "aime24"]  # App. B.4.1


def _default_ablations() -> list[Ablation]:
    return ["s1k"]


class DataConfig(StrictModel):
    source: Literal["synthetic", "collect", "released"] = "synthetic"
    synthetic_n: int = Field(default=200, gt=0)  # smoke: 200 synthetic questions
    sources: list[str] | None = None  # collect: Table B.13 names (None = all 16)
    released: Literal["s1K", "s1K-1.1", "59K"] = "59K"
    local_files: dict[str, str] = Field(default_factory=dict)  # s1-prob / s1-teasers user files
    max_per_source: int | None = Field(default=None, gt=0)
    cache_dir: str = "./cache/data"


class DecontamConfig(StrictModel):
    enabled: bool = True
    ngram: int = Field(default=8, gt=0)  # App. B.4.1
    benchmarks: list[Benchmark] = Field(default_factory=_decontam_benchmarks)


class TeacherConfig(StrictModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    trace: TraceConfig = Field(default_factory=TraceConfig)


class FilterConfig(StrictModel):
    quality: QualityConfig = Field(default_factory=QualityConfig)
    # App. B.4.2: Qwen2.5-7B-Instruct and Qwen2.5-32B-Instruct; a question is dropped if either solves it
    solvers: dict[str, LLMConfig] = Field(default_factory=dict)
    judge: LLMConfig = Field(default_factory=LLMConfig)  # Claude 3.5 Sonnet in the thesis (D-S1-1)
    solver_max_tokens: int = Field(default=4096, gt=0)
    length_tokenizer: TokenizerConfig | None = None  # Qwen2.5 tokenizer in the thesis; None = model tokenizer


class DomainConfig(StrictModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)  # Claude 3.5 Sonnet with the MSC rubric (D-S1-1)
    attempts: int = Field(default=3, gt=0)


class SelectConfig(StrictModel):
    n: int = Field(default=1000, gt=0)  # s1K
    ablations: list[Ablation] = Field(default_factory=_default_ablations)  # Table B.11 adds random/diverse/…
    preselect_pool: Literal["quality_filtered", "difficulty_filtered"] = "quality_filtered"  # D-S1-2
    math_min_thinking: int = Field(default=MATH_MIN_THINKING, gt=0)  # Algorithm 2, line 8


class EvalConfig(StrictModel):
    benchmarks: list[Benchmark] = Field(default_factory=_thesis_benchmarks)
    benchmark_paths: dict[str, str] = Field(default_factory=dict)  # local JSONL copies (Hub unreachable)
    max_items: int | None = Field(default=None, gt=0)
    synthetic_n: int = Field(default=12, gt=0)
    models: list[str] = Field(default_factory=lambda: ["base", "s1k"])  # "base" and/or trained ablations
    backend: Literal["hf", "vllm"] = "hf"
    dtype: Literal["float32", "bfloat16"] = "float32"  # App. C.3: final evaluations in full precision
    tensor_parallel_size: int = Field(default=1, gt=0)  # App. C.3: fixed, it changes results
    batch_size: int = Field(default=8, gt=0)  # App. C.3: fixed, it changes results
    forcing: BudgetForcingConfig = Field(default_factory=BudgetForcingConfig)
    settings: list[BudgetSetting] = Field(default_factory=lambda: [BudgetSetting(name="no-forcing")])
    majority: MajorityConfig = Field(default_factory=MajorityConfig)
    system_prompt: str | None = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    answer_extractor: Literal["rules", "llm"] = "rules"
    extractor_llm: LLMConfig = Field(default_factory=LLMConfig)  # official evals use gpt-4o-mini (D-S1-15)


class S1RunConfig(ExperimentConfig):
    data: DataConfig = Field(default_factory=DataConfig)
    decontam: DecontamConfig = Field(default_factory=DecontamConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    filters: FilterConfig = Field(default_factory=FilterConfig)
    domains: DomainConfig = Field(default_factory=DomainConfig)
    select: SelectConfig = Field(default_factory=SelectConfig)
    tokenizer: TokenizerConfig = Field(
        default_factory=lambda: TokenizerConfig(special_tokens=["<|im_start|>", "<|im_end|>"])
    )
    model: ModelConfig = Field(default_factory=ModelConfig)  # Qwen2.5-32B-Instruct in the paper
    sft: SFTConfig = Field(default_factory=SFTConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
