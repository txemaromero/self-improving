"""The LM ideator: SampleIdeas, ExploitVariants and ExploreNovel of Algorithm 1 (§4.5.1).

Not in the thesis (DECISIONS D-RES-13): ideas per call (default 10), sampling temperature (1.0; not sent to
Anthropic, D-LLM-1), the context budget of SubsampleToContext (100K tokens) and whether scores are shown
(yes for exploit, no for explore). Ideas are de-duplicated on their normalised ``[Experiment]`` text; if
calls return fewer ideas than asked, more calls are made, up to ``max_calls_factor`` × the needed number.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import Field

from csia.core.config.schema import LLMConfig, StrictModel
from csia.core.llm import LLMClient, LLMRequest, estimate_tokens
from csia.core.repro import derive_seed
from csia.researcher.ideator.parse import Idea, parse_ideas
from csia.researcher.ideator.prompts import load_prompt

TAGS = {"ideas": "researcher/ideas", "exploit": "researcher/exploit", "explore": "researcher/explore"}


class IdeatorConfig(StrictModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    ideas_per_call: int = Field(default=10, gt=0)  # D-RES-13 (the official code also asks for 10)
    max_tokens: int | None = Field(default=None, gt=0)  # None: the LLM config's default
    context_budget_tokens: int = Field(default=100_000, gt=0)  # SubsampleToContext (D-RES-13)
    show_scores_exploit: bool = True
    show_scores_explore: bool = False
    max_calls_factor: float = Field(default=3.0, ge=1.0)
    prompt_dir: str | None = None  # own prompt files instead of the packaged *_v1 ones (D-RES-1)


@dataclass(frozen=True)
class Scored:
    idea: Idea
    value: float | None


def format_ideas(items: Sequence[Scored], *, show_scores: bool) -> str:
    lines = []
    for k, s in enumerate(items, 1):
        score = "" if not show_scores or s.value is None else f" (value: {s.value:.4g})"
        lines.append(f"Idea {k}{score}:\n{s.idea.text}")
    return "\n\n".join(lines)


def subsample_to_context(
    items: Sequence[Scored], budget_tokens: int, *, rng: random.Random, show_scores: bool = False
) -> list[Scored]:
    """SubsampleToContext: "randomly sample ideas from previous epochs into the prompt until reaching the max
    context length" (L3304–3305). Greedy over a random permutation, skipping ideas that do not fit."""
    order = list(items)
    rng.shuffle(order)
    chosen: list[Scored] = []
    used = 0
    for s in order:
        cost = estimate_tokens(format_ideas([s], show_scores=show_scores)) + 2
        if used + cost > budget_tokens:
            continue
        chosen.append(s)
        used += cost
    return chosen


class Ideator:
    def __init__(self, client: LLMClient, cfg: IdeatorConfig, *, seed: int = 0) -> None:
        self.client = client
        self.cfg = cfg
        self.seed = seed
        self.prompts = {k: load_prompt(k, cfg.prompt_dir) for k in TAGS}

    def _request(self, kind: str, prompt: str, index: int) -> LLMRequest:
        return LLMRequest.from_prompt(
            prompt, max_tokens=self.cfg.max_tokens, sample_index=index, tag=TAGS[kind]
        )

    async def _generate(
        self, kind: str, fill: dict[str, str], n: int, *, salt: str, exclude: set[str]
    ) -> list[Idea]:
        """Ask for ``n`` new ideas (calls of ``ideas_per_call``), de-duplicated against ``exclude``."""
        if n <= 0:
            return []
        out: list[Idea] = []
        seen = set(exclude)
        k = self.cfg.ideas_per_call
        max_calls = max(1, math.ceil(self.cfg.max_calls_factor * math.ceil(n / k)))
        call = 0
        base = derive_seed(self.seed, "ideator", kind, salt) % 1_000_000
        while len(out) < n and call < max_calls:
            missing = n - len(out)
            batch = math.ceil(missing / k)
            reqs = []
            for j in range(batch):
                want = min(k, missing - j * k)
                prompt = self.prompts[kind].format(n=want, **fill)
                reqs.append(self._request(kind, prompt, base + call + j))
            call += batch
            for comp in await self.client.batch(reqs):
                if comp is None:
                    continue
                for idea in parse_ideas(comp.text):
                    if idea.key() not in seen and len(out) < n:
                        seen.add(idea.key())
                        out.append(idea)
        return out

    async def sample_ideas(
        self, context: str, n: int, *, salt: str = "", exclude: set[str] | None = None
    ) -> list[Idea]:
        """SampleIdeas(N) (Algorithm 1, line 1; also best-of-N, §4.3)."""
        return await self._generate("ideas", {"context": context}, n, salt=salt, exclude=exclude or set())

    async def exploit_variants(
        self,
        context: str,
        positives: Sequence[Scored],
        n: int,
        *,
        baseline: float,
        salt: str = "",
        exclude: set[str] | None = None,
    ) -> list[Idea]:
        """ExploitVariants(D⁺, N_exp) (Algorithm 1, line 8)."""
        if n <= 0:
            return []
        rng = random.Random(derive_seed(self.seed, "exploit-subsample", salt))
        best = sorted(positives, key=lambda s: -(s.value or 0.0))
        shown = subsample_to_context(
            best, self.cfg.context_budget_tokens, rng=rng, show_scores=self.cfg.show_scores_exploit
        )
        shown.sort(key=lambda s: -(s.value or 0.0))
        fill = {
            "context": context,
            "baseline": f"{baseline:.4g}",
            "ideas": format_ideas(shown, show_scores=self.cfg.show_scores_exploit),
        }
        return await self._generate("exploit", fill, n, salt=salt, exclude=exclude or set())

    async def explore_novel(
        self,
        context: str,
        previous: Sequence[Scored],
        n: int,
        *,
        salt: str = "",
        exclude: set[str] | None = None,
    ) -> list[Idea]:
        """ExploreNovel(D̃<t, N_expl) (Algorithm 1, lines 9–10); ``previous`` is already subsampled."""
        fill = {"context": context, "ideas": format_ideas(previous, show_scores=self.cfg.show_scores_explore)}
        return await self._generate("explore", fill, n, salt=salt, exclude=exclude or set())
