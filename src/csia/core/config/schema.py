"""Pydantic schemas shared by every experiment config."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base for all config sections: unknown keys are an error, never silently ignored."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Scale(StrEnum):
    SMOKE = "smoke"
    DEV = "dev"
    PAPER = "paper"


class RunConfig(StrictModel):
    """Where and how a run is recorded (docs/ARCHITECTURE.md §3.12)."""

    name: str = "run"
    scale: Scale = Scale.SMOKE
    seed: int = 0
    # DECISIONS D-ENV-1: local storage under ./artifacts when the environment section is empty.
    storage_root: str = "./artifacts"
    run_id: str | None = None  # default: timestamp + config hash
    wandb: bool = False
    wandb_project: str = "csia"


class LLMConfig(StrictModel):
    """One LLM endpoint. The model is always configuration, never hard-coded."""

    backend: Literal["mock", "anthropic", "openai", "openai_compatible"] = "mock"
    model: str = "mock-1"
    base_url: str | None = None
    api_key_env: str | None = None  # name of the env var; secrets never live in config files
    max_concurrency: int = Field(default=8, ge=1)
    requests_per_minute: float | None = Field(default=None, gt=0)
    tokens_per_minute: float | None = Field(default=None, gt=0)
    max_retries: int = Field(default=6, ge=0)
    retry_initial_s: float = Field(default=1.0, ge=0)
    retry_max_s: float = Field(default=60.0, ge=0)
    timeout_s: float = Field(default=600.0, gt=0)
    cache_dir: str | None = "./cache/llm"
    # Defaults for requests (each call may override them).
    temperature: float = 1.0
    top_p: float | None = None
    max_tokens: int = 1024
    # Anthropic-only: effort level (output_config.effort) and server-side refusal fallbacks.
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    fallbacks: bool = True
    # OpenAI-only: some reasoning models reject non-default sampling parameters.
    send_sampling_params: bool = True
    # Mock-only knobs (fault injection for tests).
    mock_failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mock_seed: int = 0


class CostConfig(StrictModel):
    """Spend control."""

    budget_usd: float | None = Field(default=None, ge=0)
    budget_tokens: int | None = Field(default=None, ge=0)
    confirm_threshold_usd: float = Field(default=5.0, ge=0)
    # None = the price table shipped with csia (src/csia/core/llm/pricing.yaml); set a path to override.
    pricing_file: str | None = None


class ExperimentConfig(StrictModel):
    """Common root for module configs; modules subclass it and add their own sections."""

    run: RunConfig = Field(default_factory=RunConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
