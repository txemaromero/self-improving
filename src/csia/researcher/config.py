"""Configuration schema of a researcher experiment (``configs/researcher/*.yaml``)."""

from __future__ import annotations

from pydantic import Field

from csia.core.config.schema import ExperimentConfig, LLMConfig, StrictModel
from csia.researcher.executor.config import ExecutorConfig
from csia.researcher.ideator import IdeatorConfig
from csia.researcher.rl import RLConfig
from csia.researcher.search import SearchConfig


class BestOfNSection(StrictModel):
    n: int = Field(default=50, gt=0)  # §4.3: 50 ideas per model
    budgets: list[int] = Field(default_factory=list)  # §4.5.3 / Fig. 4.7: e.g. [80, 160, 240]


class AnalysisSection(StrictModel):
    classify: bool = True  # Table 4.2 (LLM judge)
    judge: LLMConfig | None = None  # None: the ideator's LLM (the thesis does not name the judge)
    reference_model: str | None = None  # references.yaml model key, e.g. claude_4_5_opus (paper scale only)


class ResearcherRunConfig(ExperimentConfig):
    env: str = "toy"  # packaged environment (toy, grpo, nanogpt) or a path to one
    ideator: IdeatorConfig = Field(default_factory=IdeatorConfig)
    # None: self-execution, the ideator's model also writes the diffs (the thesis' search runs, L3313–3315)
    executor_llm: LLMConfig | None = None
    executor: ExecutorConfig = Field(default_factory=ExecutorConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    best_of_n: BestOfNSection = Field(default_factory=BestOfNSection)
    rl: RLConfig = Field(default_factory=RLConfig)
    analysis: AnalysisSection = Field(default_factory=AnalysisSection)

    def executor_llm_config(self) -> LLMConfig:
        return self.executor_llm or self.ideator.llm

    def judge_llm_config(self) -> LLMConfig:
        return self.analysis.judge or self.ideator.llm
