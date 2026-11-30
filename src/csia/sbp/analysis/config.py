"""Pipeline glue for the LLM-judge parts of SBP: mideval (Ap. B.2.3) and the analysis (§3.5.2, §3.6).

External LMs act only as judges here (no distillation, §3.2). Every judge call is priced first and confirmed
like any other paid command (``--yes`` above ``cost.confirm_threshold_usd``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import PackedDataset, read_jsonl, read_sharded_jsonl
from csia.core.eval import load_references
from csia.core.llm import LLMClient, confirm_cost
from csia.sbp.analysis.mideval import MidevalConfig, estimate_mideval_cost, run_mideval_sync
from csia.sbp.analysis.quality_metrics import QualityConfig, compute_quality_sync, estimate_quality_cost

if TYPE_CHECKING:
    from csia.core.infer import Generator
    from csia.sbp.config import SBPRunConfig


class AnalysisSection(StrictModel):
    mideval: MidevalConfig = Field(default_factory=MidevalConfig)
    # Ap. B.1.1: "We measure the Pair-novelty score … across different synthesizer-tuning checkpoints"
    novelty_per_snapshot: bool = True
    quality: QualityConfig = Field(default_factory=QualityConfig)  # Table 3.3
    real_docs: int | None = Field(default=None, gt=0)  # real reference documents (None = as many as sampled)
    max_real_pairs: int = Field(default=1000, gt=0)  # D_ST pairs used to calibrate mideval


def judge_client(cfg: SBPRunConfig) -> LLMClient:
    if cfg.judge.backend == "mock":
        import csia.sbp.analysis.judge_mock  # noqa: F401 - registers the judge responders
    return LLMClient.from_config(cfg.judge, cfg.cost)


def _texts(directory: str | Path) -> list[str]:
    return [r["text"] for r in read_sharded_jsonl(directory)]


def real_pairs(pairs_path: str | Path, d_texts: Sequence[str], limit: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for rec in read_jsonl(pairs_path):
        out.append((d_texts[int(rec["d1"])], d_texts[int(rec["d2"])]))
        if len(out) >= limit:
            break
    return out


def run_mideval(
    cfg: SBPRunConfig,
    *,
    snapshots: Sequence[str],
    generator_for: Callable[[str], Generator],
    docs: PackedDataset,
    d_texts: Sequence[str],
    sep_id: int,
    out_dir: Path,
    pairs_path: str | Path | None = None,
    yes: bool = False,
) -> dict[str, Any]:
    """Generate a small sample from each synthesizer snapshot, judge it, and gate on the final one."""
    from csia.sbp.synth.generate import synthesize

    a = cfg.analysis
    targets = list(snapshots) if a.novelty_per_snapshot else list(snapshots[-1:])
    samples: dict[str, list[tuple[str, str]]] = {}
    for snap in targets:
        name = Path(snap).name
        sample_dir = out_dir / "samples" / name
        if not (sample_dir / "manifest.json").exists():
            synthesize(
                generator_for(snap),
                docs,
                cfg.synthesize.generate,
                sample_dir,
                sep_id=sep_id,
                target_docs=a.mideval.sample_size,
                seed=cfg.run.seed + 1,
            )
        samples[name] = [(d_texts[int(r["d1"])], r["text"]) for r in read_sharded_jsonl(sample_dir)]
    reference = (
        real_pairs(pairs_path, d_texts, a.max_real_pairs)
        if pairs_path is not None and a.mideval.calibrate_on_real_pairs
        else None
    )
    client = judge_client(cfg)
    estimate = None
    for i, pairs in enumerate(samples.values()):
        e = estimate_mideval_cost(
            pairs,
            a.mideval,
            model=cfg.judge.model,
            prices=client.prices,
            real_pairs=reference if i == 0 else None,
        )
        estimate = e if estimate is None else estimate + e
    if estimate is not None:
        confirm_cost(estimate, cfg.cost.confirm_threshold_usd, yes)
    per_snapshot: dict[str, Any] = {}
    final_name = Path(snapshots[-1]).name
    result = None
    for name, pairs in samples.items():
        r = run_mideval_sync(client, pairs, a.mideval, real_pairs=reference if name == final_name else None)
        per_snapshot[name] = r.to_dict()
        if name == final_name:
            result = r
    assert result is not None
    (out_dir / "mideval.json").write_text(json.dumps(per_snapshot, indent=2, default=str), encoding="utf-8")
    novelty = {k: v["metrics"]["pair_novelty"]["rate"] for k, v in per_snapshot.items()}
    return {
        "passed": result.passed,
        "reasons": result.reasons,
        "final": per_snapshot[final_name],
        "pair_novelty_by_snapshot": novelty,
        "judge_usage": client.summary(),
    }


def run_analysis(
    cfg: SBPRunConfig,
    *,
    synthetic_dir: str | Path,
    d_pretrain_dir: str | Path,
    out_dir: Path,
    yes: bool = False,
) -> dict[str, Any]:
    """Table 3.3 on the synthesized data, with the real documents as reference (pair metrics n.a.)."""
    a = cfg.analysis
    d_texts = _texts(d_pretrain_dir)
    syn = list(read_sharded_jsonl(synthetic_dir))
    syn_docs = [r["text"] for r in syn]
    syn_pairs = [(d_texts[int(r["d1"])], r["text"]) for r in syn]
    real_docs = d_texts[: a.real_docs] if a.real_docs else d_texts
    client = judge_client(cfg)
    kwargs: dict[str, Any] = {
        "synthetic_docs": syn_docs,
        "synthetic_pairs": syn_pairs,
        "real_docs": real_docs,
    }
    confirm_cost(
        estimate_quality_cost(a.quality, model=cfg.judge.model, prices=client.prices, **kwargs),
        cfg.cost.confirm_threshold_usd,
        yes,
    )
    res = compute_quality_sync(client, a.quality, **kwargs)
    data = res.to_dict()
    (out_dir / "quality.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    refs = load_references(Path(__file__).resolve().parents[1] / "references.yaml")
    rep = res.to_report(refs, {"synthetic": cfg.eval.report_scale, "real": "real"})
    rep.notes.append(f"Juez: {cfg.judge.backend}/{cfg.judge.model} (la memoria no nombra el juez, §3.5.2).")
    report_md = out_dir / "quality_report.md"
    report_md.write_text(rep.to_markdown() + "\n" + res.to_markdown(), encoding="utf-8")
    return {
        "quality": data,
        "report_md": str(report_md),
        "n_synthetic": len(syn_docs),
        "n_real": len(real_docs),
        "judge_usage": client.summary(),
    }
