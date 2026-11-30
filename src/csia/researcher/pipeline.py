"""The researcher experiments behind the CLI: search, best-of-N, RL and the analyses (Ch. 4, App. C)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from csia.core.eval import load_references
from csia.core.llm import CostEstimate
from csia.researcher.analysis.report import (
    REFERENCES,
    best_of_n_report,
    category_report,
    export_trajectories,
    rl_report,
    search_report,
)
from csia.researcher.config import ResearcherRunConfig
from csia.researcher.env.base import build_context, load_env
from csia.researcher.ideator import Ideator
from csia.researcher.runner import (
    ExecutorEvaluator,
    estimate_search_cost,
    make_client,
    make_executor,
    pricing_client,
)
from csia.researcher.search import SearchStore, best_of_n, evolutionary_search
from csia.researcher.search.evolutionary import config_hash


def _beta(cfg: ResearcherRunConfig) -> float:
    env = load_env(cfg.env)
    return cfg.search.beta if cfg.search.beta is not None else env.spec.beta


def _title(cfg: ResearcherRunConfig, what: str) -> str:
    return f"Investigador — {cfg.run.name} ({cfg.env}, escala {cfg.run.scale.value}): {what}"


async def run_search(cfg: ResearcherRunConfig, run_dir: Path, *, stop_after_epoch: int | None = None) -> str:
    env = load_env(cfg.env)
    beta = _beta(cfg)
    store = SearchStore(run_dir / "search")
    store.open(
        config_hash(
            cfg.search,
            env_name=env.spec.name,
            beta=beta,
            extra={"ideator": cfg.ideator.model_dump(mode="json")},
        ),
        {
            "env": env.spec.name,
            "beta": beta,
            "batch_size": cfg.search.batch_size,
            "num_batches": cfg.search.num_batches,
        },
    )
    ideator = Ideator(make_client(cfg.ideator.llm, cfg), cfg.ideator, seed=cfg.search.seed)
    evaluator = ExecutorEvaluator(make_executor(cfg, run_dir, env))
    res = await evolutionary_search(
        ideator,
        evaluator,
        build_context(env),
        cfg.search,
        store,
        beta=beta,
        stop_after_epoch=stop_after_epoch,
    )
    refs = load_references(REFERENCES)
    rep = search_report(
        res.records,
        env.spec.metric,
        refs,
        env_name=env.spec.name,
        title=_title(cfg, "búsqueda evolutiva (Algoritmo 1)"),
        reference_model=cfg.analysis.reference_model,
        beta=beta,
    )
    if res.interrupted:
        rep.notes.append(
            "Búsqueda interrumpida a propósito (--stop-after-epoch); se reanuda con el mismo comando."
        )
    _scale_note(cfg, rep)
    text = rep.to_markdown()
    _write(run_dir, "search_report.md", text)
    return text


async def run_best_of_n(cfg: ResearcherRunConfig, run_dir: Path) -> str:
    env = load_env(cfg.env)
    n = max([cfg.best_of_n.n, *cfg.best_of_n.budgets])
    store = SearchStore(run_dir / "best_of_n")
    store.open(
        config_hash(cfg.search, env_name=env.spec.name, beta=env.spec.beta, extra={"best_of_n": n}), {"n": n}
    )
    ideator = Ideator(make_client(cfg.ideator.llm, cfg), cfg.ideator, seed=cfg.search.seed)
    recs = await best_of_n(
        ideator, ExecutorEvaluator(make_executor(cfg, run_dir, env)), build_context(env), n, store
    )
    refs = load_references(REFERENCES)
    rep = best_of_n_report(
        recs,  # the whole pool: the headline uses its first n ideas, the Fig. 4.7 budgets its prefixes
        env.spec.metric,
        refs,
        n=cfg.best_of_n.n,
        env_name=env.spec.name,
        title=_title(cfg, f"best-of-{cfg.best_of_n.n}"),
        reference_model=cfg.analysis.reference_model,
        budgets=cfg.best_of_n.budgets,
    )
    if cfg.best_of_n.budgets:
        rep.notes.append(
            "Presupuestos de la Fig. 4.7: prefijos de un único pool de ideas (DECISIONS D-RES-18); compárese con las "
            "primeras épocas de `csia researcher search`."
        )
    _scale_note(cfg, rep)
    text = rep.to_markdown()
    _write(run_dir, "best_of_n_report.md", text)
    return text


async def run_rl_experiment(cfg: ResearcherRunConfig, run_dir: Path) -> str:
    from csia.researcher.mock import CATALOG
    from csia.researcher.rl import make_policy, run_rl

    env = load_env(cfg.env)
    candidates = None
    if cfg.rl.backend == "mock":  # candidate completions of the mock policy: the mock ideator's catalog
        candidates = [f"[Experiment] {e}\n[Code Changes] {c}" for e, c, _ in CATALOG]
    policy = make_policy(cfg.rl, candidates=candidates)
    stats = await run_rl(
        policy,
        ExecutorEvaluator(make_executor(cfg, run_dir, env)),
        build_context(env),
        cfg.rl,
        run_dir / "rl",
    )
    rep = rl_report(
        stats,
        load_references(REFERENCES),
        env_name=env.spec.name,
        title=_title(cfg, "RL desde la recompensa de ejecución"),
    )
    _scale_note(cfg, rep)
    text = rep.to_markdown()
    _write(run_dir, "rl_report.md", text)
    return text


def analysis_records(run_dir: Path) -> list[dict[str, Any]]:
    """Every executed idea of the run that ``analyze`` classifies: the search's, then best-of-N's."""
    records: list[dict[str, Any]] = []
    for sub in ("search", "best_of_n"):
        if (run_dir / sub).exists():
            for r in SearchStore(run_dir / sub).all_records():
                records.append({**r, "source": sub})
    return records


def estimate_analysis(cfg: ResearcherRunConfig, run_dir: Path) -> tuple[CostEstimate, str]:
    """``analyze --dry-run``: the judge's cost estimate and what it covers; no LLM call, nothing written.

    With executed ideas in ``run_dir`` the estimate is over their actual classification prompts; before any
    run it is over the planned search ideas (``batch_size × num_batches``, Table 4.2), like ``search --dry-run``.
    """
    from csia.researcher.analysis.classify import estimate_classify_cost

    if not cfg.analysis.classify:
        return CostEstimate(usd=0.0), "analysis.classify = false: no judge calls (reports only)"
    records = analysis_records(run_dir)
    if records:
        judge = pricing_client(cfg.judge_llm_config(), cfg)
        context = build_context(load_env(cfg.env))
        est = estimate_classify_cost(judge, context, [r["idea"] for r in records])
        n_search = sum(r["source"] == "search" for r in records)
        what = f"{len(records)} executed ideas ({n_search} search, {len(records) - n_search} best-of-N)"
        return est, what
    est = estimate_search_cost(cfg, method="search", include_judge=True)["judge (Table 4.2)"]
    n = cfg.search.batch_size * cfg.search.num_batches
    return est, f"no executed ideas yet in this run directory: the {n} planned search ideas"


async def run_analysis(cfg: ResearcherRunConfig, run_dir: Path, *, yes: bool = False) -> str:
    """Table 4.2 classification over every executed idea, all reports, and the trajectories JSONL."""
    from csia.core.llm import confirm_cost
    from csia.researcher.analysis.classify import category_table, classify_ideas, estimate_classify_cost

    env = load_env(cfg.env)
    refs = load_references(REFERENCES)
    records = analysis_records(run_dir)
    if not records:
        return "No hay resultados en el directorio de ejecución: ejecute antes `search` o `best-of-n`."
    sections = []
    if cfg.analysis.classify:
        judge = make_client(cfg.judge_llm_config(), cfg)
        context = build_context(env)
        ideas = [r["idea"] for r in records]
        confirm_cost(estimate_classify_cost(judge, context, ideas), cfg.cost.confirm_threshold_usd, yes)
        cats = await classify_ideas(judge, context, ideas)
        for r, c in zip(records, cats, strict=True):
            r["category"] = c
        for sub in ("search", "best_of_n"):
            recs = [r for r in records if r["source"] == sub]
            if recs:
                table = category_table(recs, env.spec.metric.direction)
                sections.append(
                    category_report(
                        table,
                        env_name=env.spec.name,
                        title=_title(cfg, f"hiperparámetro frente a algorítmica ({sub}, Tabla 4.2)"),
                        reference_model=cfg.analysis.reference_model,
                        refs=refs,
                        percent_metric=env.spec.name == "grpo",
                    ).to_markdown()
                )
    for name in ("search_report.md", "best_of_n_report.md", "rl_report.md"):
        p = run_dir / "reports" / name
        if p.exists():
            sections.append(p.read_text(encoding="utf-8"))
    n = export_trajectories(records, run_dir / "reports" / "trajectories.jsonl")
    sections.append(f"Trayectorias exportadas: {n} ideas en `reports/trajectories.jsonl`.\n")
    text = "\n".join(sections)
    _write(run_dir, "report.md", text)
    summary = {
        "n_records": len(records),
        "categories": {
            c: sum(r.get("category") == c for r in records) for c in ("hyperparameter", "algorithmic")
        },
    }
    _write(run_dir, "summary.json", json.dumps(summary, indent=2))
    return text


def _scale_note(cfg: ResearcherRunConfig, rep: Any) -> None:
    if cfg.run.scale.value != "paper" or cfg.analysis.reference_model is None:
        rep.notes.append(
            "Sin referencias de la memoria: solo son comparables a escala `paper` en los entornos GRPO y nanoGPT con "
            "`analysis.reference_model` fijado (la memoria usa Claude-4.5-Opus/Sonnet y GPT-5, D-RES-15)."
        )


def _write(run_dir: Path, name: str, text: str) -> None:
    out = run_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text, encoding="utf-8")
