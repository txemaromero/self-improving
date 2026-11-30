"""Configuration schema of an SBP experiment (``configs/sbp/*.yaml``).

Thesis values are the defaults only where they cannot hurt a laptop run (e.g. α = 0.75, T = 1.0,
top-p = 0.9); sizes, budgets and learning rates live in the ``smoke``/``dev``/``paper`` configs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from csia.core.config.schema import ExperimentConfig, LLMConfig, StrictModel
from csia.core.models import TokenizerConfig
from csia.core.train import BudgetConfig, OptimConfig, ScheduleConfig, TrainConfig
from csia.sbp.analysis.config import AnalysisSection
from csia.sbp.data.dclm import CorpusConfig, SplitConfig
from csia.sbp.eval.config import EvalSection
from csia.sbp.model.llama_qknorm import ArchConfig
from csia.sbp.pairing.config import PairingConfig
from csia.sbp.synth.format import SEP
from csia.sbp.synth.generate import GenerateConfig

Arm = Literal["baseline", "oracle", "sbp"]


def _all_arms() -> list[Arm]:
    return ["baseline", "oracle", "sbp"]


def _sbp_tokenizer() -> TokenizerConfig:
    # §3.4.1: "a customized BPE tokenization with a vocabulary size of 49,152" (trained on D_pretrain,
    # DECISIONS D-SBP-10); <|sep|> joins d1 and d2 (D-SBP-10)
    return TokenizerConfig(kind="bpe", vocab_size=49_152, special_tokens=[SEP])


def _pretrain_train() -> TrainConfig:
    # §3.4.2: 2,048 × 4,096, cosine with 5 % warmup, 1e-2 → 5e-5; AdamW (0.9, 0.95), wd 0.1, clip 1.0 (D-SBP-1)
    return TrainConfig(
        seq_len=4096,
        batch_size=2048,
        micro_batch_size=8,
        optim=OptimConfig(lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1, grad_clip=1.0),
        schedule=ScheduleConfig(kind="cosine", warmup_ratio=0.05, min_lr=5e-5),
        precision="bf16",
    )


def _synth_tune_train() -> TrainConfig:
    # Ap. B.1.1: constant lr 5e-6, 16M tokens per step (2,048 × 8,192 nominal, D-SBP-15), context 8,192
    return TrainConfig(
        seq_len=8192,
        batch_size=2048,
        micro_batch_size=4,
        budget=BudgetConfig(kind="epochs", value=1, source="pairs"),
        optim=OptimConfig(lr=5e-6, betas=(0.9, 0.95), weight_decay=0.1, grad_clip=1.0),
        schedule=ScheduleConfig(kind="constant", warmup_ratio=0.0),
        precision="bf16",
    )


class DataSection(StrictModel):
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)
    split: SplitConfig = Field(default_factory=lambda: SplitConfig(d_pretrain_tokens=10_000_000_000))
    tokenizer_train_docs: int = Field(default=1_000_000, gt=0)  # pool sample for the BPE (own choice)


class PretrainSection(StrictModel):
    """Compute-matched arms (§3.4.2). ``synth_tokens`` = ‖S_pretrain‖ of the SBP arm."""

    train: TrainConfig = Field(default_factory=_pretrain_train)
    budget_tokens: int = Field(default=200_000_000_000, gt=0)  # 200B-scale
    synth_tokens: int = Field(default=75_000_000_000, ge=0)  # 200B-scale: 75B (§3.4.2)
    arms: list[Arm] = Field(default_factory=_all_arms)
    # Ap. B.1.2 mixture sweep: extra SBP arms with other ‖S_pretrain‖ (e.g. 0, 25B, 50B, 100B)
    sweep_synth_tokens: list[int] = Field(default_factory=list)
    # smoke only: if synthesis produced fewer tokens than asked, train on what exists (recorded in the report)
    allow_short_synthetic: bool = False


class SynthTuneSection(StrictModel):
    init_from: Literal["baseline"] = "baseline"  # §3.3.2: "initialize pθ at the pretrained checkpoint"
    train: TrainConfig = Field(default_factory=_synth_tune_train)
    max_pairs: int | None = Field(default=None, gt=0)


class SynthesizeSection(StrictModel):
    generate: GenerateConfig = Field(default_factory=GenerateConfig)
    extra_tokens: int | None = Field(default=None, ge=0)  # margin over max ‖S‖ (default: one block)


class SBPRunConfig(ExperimentConfig):
    data: DataSection = Field(default_factory=DataSection)
    tokenizer: TokenizerConfig = Field(default_factory=_sbp_tokenizer)
    arch: ArchConfig = Field(default_factory=lambda: ArchConfig(size="3b"))
    pretrain: PretrainSection = Field(default_factory=PretrainSection)
    pairing: PairingConfig = Field(default_factory=PairingConfig)
    synth_tune: SynthTuneSection = Field(default_factory=SynthTuneSection)
    synthesize: SynthesizeSection = Field(default_factory=SynthesizeSection)
    judge: LLMConfig = Field(default_factory=LLMConfig)  # external LM-as-judge: analysis only (§3.5.2)
    analysis: AnalysisSection = Field(default_factory=AnalysisSection)
    eval: EvalSection = Field(default_factory=EvalSection)

    @model_validator(mode="after")
    def _check(self) -> SBPRunConfig:
        from csia.sbp.synth.provenance import check_config

        check_config(self.model_dump(mode="json"))  # no distillation (§3.2, DECISIONS D-SBP-16)
        if SEP not in self.tokenizer.special_tokens and self.tokenizer.kind == "bpe":
            raise ValueError(f"tokenizer.special_tokens must contain {SEP!r} (d1 <sep> d2, D-SBP-10)")
        if self.arch.context < self.pretrain.train.seq_len:
            raise ValueError("arch.context must be at least pretrain.train.seq_len")
        # synthesizer-tuning runs at 8,192 on a model pretrained at 4,096 (§3.4.1): RoPE extrapolates and the
        # synth_tune stage raises max_position_embeddings accordingly
        if "sbp" in self.pretrain.arms and "baseline" not in self.pretrain.arms:
            raise ValueError("the SBP arm needs the baseline (the synthesizer is initialised from it)")
        return self
