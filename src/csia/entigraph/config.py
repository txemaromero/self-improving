"""Configuration schema of an EntiGraph experiment (``configs/entigraph/*.yaml``).

Paper values (Ap. A.2, §2.4) are set in ``*_paper.yaml``; the defaults here are small and CPU-friendly.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from csia.core.config.schema import ExperimentConfig, LLMConfig, StrictModel
from csia.core.models import ModelConfig
from csia.core.train import TrainConfig
from csia.entigraph.data.redpajama import ReplayConfig
from csia.entigraph.eval.closed_book_qa import QAEvalConfig
from csia.entigraph.eval.rag import RAGConfig
from csia.entigraph.eval.summarization import SummarizationConfig
from csia.entigraph.synth.entigraph import EntiGraphSynthConfig
from csia.entigraph.synth.released import RELEASED_CORPUS
from csia.entigraph.synth.rephrase import QA_SFT_TOKENS_QUALITY, RepeatedSynthConfig
from csia.entigraph.train.cpt import TokenizerConfig
from csia.entigraph.train.instruct import InstructConfig


class DataConfig(StrictModel):
    source: Literal["fixture", "quality", "coursera", "generic"] = "fixture"
    path: str | None = None  # local copy (directory or file); None + download=true fetches from GitHub
    cache_dir: str = "./cache/data"
    download: bool = False  # explicit opt-in to network access
    fixture_articles: int = Field(default=6, gt=0)
    fixture_questions: int = Field(default=4, gt=0)
    max_articles: int | None = Field(default=None, gt=0)
    default_author: str = ""
    default_year: str = ""
    validation_fraction: float = Field(default=0.1, ge=0, lt=1)  # DECISIONS D-EG-7
    split_seed: int = 0


class ReleasedConfig(StrictModel):
    hf_id: str = RELEASED_CORPUS
    split: str = "train"
    text_field: str | None = None
    max_records: int | None = None


class SynthStageConfig(StrictModel):
    method: Literal["entigraph", "rephrase", "qa_sft", "raw", "released", "existing"] = "entigraph"
    entigraph: EntiGraphSynthConfig = Field(default_factory=EntiGraphSynthConfig)
    rephrase: RepeatedSynthConfig = Field(default_factory=RepeatedSynthConfig)
    qa_sft: RepeatedSynthConfig = Field(
        default_factory=lambda: RepeatedSynthConfig(total_tokens=QA_SFT_TOKENS_QUALITY, styles=["qa"])
    )
    released: ReleasedConfig = Field(default_factory=ReleasedConfig)
    corpus_dir: str | None = None  # method=existing: reuse an already generated corpus (scaling runs)
    subsample_tokens: int | None = Field(default=None, gt=0)  # scaling experiment (Fig. 2.2)


class BasePretrainConfig(StrictModel):
    """Smoke only: briefly pretrain the randomly initialised tiny model on replay text so the "base"
    model is a (very small) pretrained LM, mirroring the thesis' Llama 3 8B Base starting point."""

    enabled: bool = False
    train: TrainConfig = Field(default_factory=TrainConfig)


EvalModel = Literal["base", "cpt", "instruct"]


def _default_eval_models() -> list[EvalModel]:
    return ["base", "cpt"]


class RAGStageConfig(RAGConfig):
    """Open-book RAG evaluation (§2.6, Ap. A.4) as an optional pipeline stage."""

    enabled: bool = False
    models: list[EvalModel] = Field(default_factory=_default_eval_models)


class SummarizationStageConfig(SummarizationConfig):
    """Closed-book summarization (§2.4.3, Ap. A.7.2) as an optional pipeline stage.

    Human summaries come from sQuALITY (needs network, GitHub) or, for ``smoke`` only, a ``fixture``
    placeholder (the first paragraph of each article) that exercises the plumbing and means nothing.
    """

    enabled: bool = False
    model: EvalModel = "instruct"  # Fig. 2.3 evaluates EntiGraph Instruct / Raw Instruct
    human: Literal["squality", "fixture"] = "squality"
    squality_version: str = "v1-3/txt"
    squality_dir: str | None = None  # local copy; None + data.download=true fetches it


class EvalStageConfig(StrictModel):
    models: list[EvalModel] = Field(default_factory=_default_eval_models)
    backend: Literal["hf", "vllm"] = "hf"
    task: Literal["quality", "coursera", "generic"] = "quality"
    qa: QAEvalConfig = Field(default_factory=QAEvalConfig)
    tensor_parallel_size: int = Field(default=1, gt=0)
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    rag: RAGStageConfig = Field(default_factory=RAGStageConfig)
    summarization: SummarizationStageConfig = Field(default_factory=SummarizationStageConfig)


class AnalysisConfig(StrictModel):
    lexical: bool = True
    lexical_ns: list[int] = Field(default_factory=lambda: [2, 4, 8, 16])  # Table 2.3
    lexical_articles: int = Field(default=100, gt=0)  # §2.5.2
    factuality_export: bool = True
    factuality_sentences: int = Field(default=150, gt=0)  # §2.5.2


class ScaleConfig(StrictModel):
    """Scaling experiment (Fig. 2.2): subsample the EntiGraph corpus to each size, train and evaluate."""

    grid_tokens: list[int] = Field(default_factory=lambda: [1_000, 2_000, 4_000])
    runner: Literal["local", "slurm", "kubernetes"] = "local"
    max_parallel: int = Field(default=1, gt=0)
    cpus: int = 1
    gpus: int = 0
    memory_gb: float = 8.0
    time_limit_s: int = 6 * 3600
    slurm_partition: str | None = None
    k8s_image: str | None = None


class EntiGraphRunConfig(ExperimentConfig):
    data: DataConfig = Field(default_factory=DataConfig)
    synth: SynthStageConfig = Field(default_factory=SynthStageConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    base_pretrain: BasePretrainConfig = Field(default_factory=BasePretrainConfig)
    cpt: TrainConfig = Field(default_factory=TrainConfig)
    instruct: InstructConfig = Field(default_factory=InstructConfig)
    eval: EvalStageConfig = Field(default_factory=EvalStageConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    scale: ScaleConfig = Field(default_factory=ScaleConfig)
    judge_llm: LLMConfig = Field(default_factory=LLMConfig)  # LLM judge for summaries (Ap. A.7.2)
