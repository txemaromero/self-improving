"""End-to-end s1 experiment as a resumable pipeline (``csia s1 …``).

Stages: data → decontam → traces → quality → difficulty → domains → select → tokenizer → sft → eval → report.

* Paid LLM calls happen in ``traces`` (teacher), ``difficulty`` (solvers + judge) and ``domains``; each
  stage confirms its cost estimate (``--yes`` above ``cost.confirm_threshold_usd``).
* ``data.source=released`` loads the published datasets: s1K / s1K-1.1 already are the selection (the data
  stages pass them through); the 59K pool already carries the teacher traces.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from csia.core.eval import Measured, Report, load_references
from csia.core.infer import Generator, HFGenerator
from csia.core.llm import CostEstimate, LLMClient, confirm_cost, estimate_tokens
from csia.core.logging import MetricsLogger
from csia.core.models import build_causal_lm, build_tokenizer, reload_tokenizer, save_tokenizer
from csia.core.pipeline import Pipeline, Stage, StageContext
from csia.core.repro import seed_everything
from csia.s1.config import S1RunConfig
from csia.s1.data.decontam import decontaminate, overlapping
from csia.s1.data.domains import classify_all, domain_title
from csia.s1.data.filters import (
    add_thinking_lengths,
    attempt_and_grade,
    difficulty_filter,
    grade_teacher,
    quality_filter,
)
from csia.s1.data.schema import EvalItem, S1Example, load_examples, save_examples
from csia.s1.data.select import select
from csia.s1.data.synthetic import synthetic_pool
from csia.s1.data.traces import generate_traces
from csia.s1.eval.run import (
    Scorer,
    SettingResult,
    evaluate_setting,
    majority_curve,
    paired_difference,
    rule_scorer,
)
from csia.s1.prompts import DEFAULT_SYSTEM, IM_END, IM_START, training_text
from csia.s1.train.sft import run_sft

log = logging.getLogger(__name__)
REFERENCES = Path(__file__).with_name("references.yaml")


def _client(cfg: S1RunConfig, llm: Any) -> LLMClient:
    if llm.backend == "mock":
        import csia.s1.mock  # noqa: F401 - registers the s1 responders
    return LLMClient.from_config(llm, cfg.cost)


def _estimate(client: LLMClient, n: int, in_tokens: int, out_tokens: int) -> CostEstimate:
    return CostEstimate.for_requests(client.config.model, n, n * in_tokens, n * out_tokens, client.prices)


def answer_processor(cfg: S1RunConfig) -> Any:
    """The official LLM answer processor for ``eval.answer_extractor: llm`` (D-S1-15), or None for rules.

    Refuses an unpriced processor model under a USD budget: the budget would reject every call and the
    processor would silently fall back to the rules for the whole evaluation (D-LLM-4).
    """
    if cfg.eval.answer_extractor != "llm":
        return None
    from csia.core.llm import PriceTable
    from csia.core.llm.client import DEFAULT_PRICING
    from csia.s1.eval.grading import LLMAnswerExtractor

    llm = cfg.eval.extractor_llm
    prices = PriceTable.from_yaml(cfg.cost.pricing_file or DEFAULT_PRICING)
    if llm.backend != "mock" and cfg.cost.budget_usd is not None and prices.get(llm.model) is None:
        raise ValueError(
            f"eval.answer_extractor=llm: no price for {llm.model!r} under a USD budget; add it to the pricing "
            "file, set cost.budget_tokens instead, or use eval.answer_extractor=rules"
        )
    return LLMAnswerExtractor(_client(cfg, llm))


def load_eval_items(cfg: S1RunConfig, benchmarks: list[str] | None = None) -> list[EvalItem]:
    from csia.s1.eval.benchmarks import load_benchmark, synthetic_benchmark

    items: list[EvalItem] = []
    for name in benchmarks if benchmarks is not None else cfg.eval.benchmarks:
        if name == "synthetic":
            got = synthetic_benchmark(cfg.eval.synthetic_n, seed=cfg.run.seed)
        else:
            got = load_benchmark(name, path=cfg.eval.benchmark_paths.get(name), seed=cfg.run.seed)
        items += got[: cfg.eval.max_items] if cfg.eval.max_items else got
    return items


def build_pipeline(cfg: S1RunConfig, run_dir: str | Path, *, yes: bool = False) -> Pipeline:
    run_dir = Path(run_dir)
    seed = cfg.run.seed
    released_selection = cfg.data.source == "released" and cfg.data.released in ("s1K", "s1K-1.1")

    def path(ctx: StageContext, stage: str, key: str = "path") -> list[S1Example]:
        return load_examples(ctx.output(stage, key))

    def data(ctx: StageContext) -> dict[str, Any]:
        problems: list[str] = []
        if cfg.data.source == "synthetic":
            pool = synthetic_pool(cfg.data.synthetic_n, seed=seed)
        elif cfg.data.source == "released":
            from csia.s1.data.collect import load_released

            pool = load_released(cfg.data.released)
        else:
            from csia.s1.data.collect import check_counts, collect

            pool = list(
                collect(
                    cfg.data.sources or None,
                    cache_dir=cfg.data.cache_dir,
                    local_files=cfg.data.local_files,
                    max_per_source=cfg.data.max_per_source,
                )
            )
            counts: dict[str, int] = {}
            for e in pool:
                counts[e.source] = counts.get(e.source, 0) + 1
            problems = check_counts(counts)
        out = ctx.stage_dir / "pool.jsonl"
        save_examples(out, pool)
        by_source: dict[str, int] = {}
        for e in pool:
            by_source[e.source] = by_source.get(e.source, 0) + 1
        return {"path": str(out), "n": len(pool), "by_source": by_source, "count_problems": problems}

    def decontam(ctx: StageContext) -> dict[str, Any]:
        pool = path(ctx, "data")
        if not cfg.decontam.enabled or released_selection:
            kept, info = pool, {"skipped": True}
        else:
            bench: list[str] = [b for b in cfg.decontam.benchmarks if b != "synthetic"]
            if cfg.data.source == "synthetic":
                bench = ["synthetic"]  # smoke: decontaminate against the synthetic benchmark
            eval_q = [it.question for it in load_eval_items(cfg, list(bench))]
            kept, stats = decontaminate(pool, eval_q, n=cfg.decontam.ngram)
            info = vars(stats)
        out = ctx.stage_dir / "pool.jsonl"
        save_examples(out, kept)
        return {"path": str(out), "n": len(kept), **info}

    def traces(ctx: StageContext) -> dict[str, Any]:
        pool = path(ctx, "decontam")
        missing = [e for e in pool if e.thinking is None and e.teacher_error is None]
        usage: dict[str, Any] = {}
        if missing:
            teacher = _client(cfg, cfg.teacher.llm)
            avg_in = sum(estimate_tokens(e.question) for e in missing) // max(1, len(missing))
            confirm_cost(
                _estimate(teacher, len(missing), avg_in, cfg.teacher.trace.max_tokens),
                cfg.cost.confirm_threshold_usd,
                yes,
            )
            from csia.core.data import ProgressLedger

            asyncio.run(
                generate_traces(
                    teacher, missing, cfg.teacher.trace, ProgressLedger(ctx.stage_dir / "ledger.sqlite")
                )
            )
            usage = teacher.summary()
        out = ctx.stage_dir / "pool.jsonl"
        save_examples(out, pool)
        return {
            "path": str(out),
            "n": len(pool),
            "errors": sum(e.teacher_error is not None for e in pool),
            "generated": len(missing),
            "llm_usage": usage,
        }

    def quality(ctx: StageContext) -> dict[str, Any]:
        pool = path(ctx, "traces")
        kept, stats = (pool, None) if released_selection else quality_filter(pool, cfg.filters.quality)
        tok = _length_tokenizer(ctx)
        add_thinking_lengths(kept, lambda t: len(tok(t, add_special_tokens=False)["input_ids"]))
        out = ctx.stage_dir / "pool.jsonl"
        save_examples(out, kept)
        return {"path": str(out), "n": len(kept), "stats": None if stats is None else vars(stats)}

    def _length_tokenizer(ctx: StageContext) -> Any:
        if cfg.filters.length_tokenizer is not None:
            return build_tokenizer(cfg.filters.length_tokenizer, [])
        if cfg.tokenizer.kind == "pretrained":
            return build_tokenizer(cfg.tokenizer, [])
        # smoke: a local BPE trained on the pool itself
        pool = path(ctx, "traces")
        texts = [e.question + "\n" + (e.thinking or "") for e in pool]
        return build_tokenizer(cfg.tokenizer, texts)

    def difficulty(ctx: StageContext) -> dict[str, Any]:
        pool = path(ctx, "quality")
        if released_selection:
            out = ctx.stage_dir / "pool.jsonl"
            save_examples(out, pool)
            return {"path": str(out), "n": len(pool), "skipped": True}
        judge = _client(cfg, cfg.filters.judge)
        solvers = {name: _client(cfg, llm) for name, llm in cfg.filters.solvers.items()}
        avg_in = sum(estimate_tokens(e.question) for e in pool) // max(1, len(pool))
        # only what is not graded yet is paid for (released 59K already carries the grades, D-S1-22)
        n_teacher = sum(e.teacher_correct is None for e in pool)
        missing = {name: sum(e.model_correct.get(name) is None for e in pool) for name in solvers}
        n_judge = n_teacher + sum(missing.values())
        est = _estimate(judge, n_judge, avg_in + cfg.filters.solver_max_tokens, 512)
        for name, c in solvers.items():
            est = est + _estimate(c, missing[name], avg_in, cfg.filters.solver_max_tokens)
        confirm_cost(est, cfg.cost.confirm_threshold_usd, yes)
        asyncio.run(grade_teacher(judge, pool))
        asyncio.run(attempt_and_grade(solvers, judge, pool, max_tokens=cfg.filters.solver_max_tokens))
        hard = difficulty_filter(pool, list(solvers))
        graded = ctx.stage_dir / "graded.jsonl"
        save_examples(graded, pool)  # quality pool with grades (needed by pre-selection and ablations)
        out = ctx.stage_dir / "pool.jsonl"
        save_examples(out, hard)
        return {
            "path": str(out),
            "graded": str(graded),
            "n": len(hard),
            "teacher_correct_rate": sum(bool(e.teacher_correct) for e in pool) / max(1, len(pool)),
            "llm_usage": {"judge": judge.summary(), **{k: c.summary() for k, c in solvers.items()}},
        }

    def domains(ctx: StageContext) -> dict[str, Any]:
        graded = (
            load_examples(ctx.output("difficulty", "graded"))
            if "graded" in ctx.outputs["difficulty"]
            else path(ctx, "difficulty")
        )
        hard_ids = {e.id for e in path(ctx, "difficulty")}
        needs = [e for e in graded if e.domain is None]
        unclassified = 0
        if needs and not released_selection:
            client = _client(cfg, cfg.domains.llm)
            confirm_cost(_estimate(client, len(needs), 3000, 256), cfg.cost.confirm_threshold_usd, yes)
            unclassified = asyncio.run(classify_all(client, needs, attempts=cfg.domains.attempts))
        out_q = ctx.stage_dir / "quality.jsonl"
        out_h = ctx.stage_dir / "difficulty.jsonl"
        save_examples(out_q, graded)
        save_examples(out_h, [e for e in graded if e.id in hard_ids])
        by_domain: dict[str, int] = {}
        for e in graded:
            if e.id in hard_ids:
                by_domain[domain_title(e.domain)] = by_domain.get(domain_title(e.domain), 0) + 1
        return {
            "quality": str(out_q),
            "difficulty": str(out_h),
            "unclassified": unclassified,
            "by_domain": by_domain,
        }

    def select_stage(ctx: StageContext) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if released_selection:
            sel = path(ctx, "data")
            p = ctx.stage_dir / "s1k.jsonl"
            save_examples(p, sel)
            return {"s1k": {"path": str(p), "n": len(sel)}}
        quality_pool = [e for e in load_examples(ctx.output("domains", "quality")) if e.domain is not None]
        hard_pool = [e for e in load_examples(ctx.output("domains", "difficulty")) if e.domain is not None]
        for ab in cfg.select.ablations:
            sel = (
                select(
                    ab,
                    quality_pool=quality_pool,
                    difficulty_pool=hard_pool,
                    n=cfg.select.n,
                    seed=seed,
                    preselect_pool=cfg.select.preselect_pool,
                )
                if ab != "s1k"
                else _s1k(quality_pool, hard_pool)
            )
            p = ctx.stage_dir / f"{ab}.jsonl"
            save_examples(p, sel)
            out[ab] = {
                "path": str(p),
                "n": len(sel),
                "thinking_tokens": sum(e.thinking_length or 0 for e in sel),
                "n_domains": len({e.domain for e in sel}),
            }
        return out

    def _s1k(quality_pool: list[S1Example], hard_pool: list[S1Example]) -> list[S1Example]:
        from csia.s1.data.select import algorithm2

        pre = quality_pool if cfg.select.preselect_pool == "quality_filtered" else hard_pool
        return algorithm2(
            hard_pool,
            cfg.select.n,
            seed=seed,
            preselect_from=pre,
            math_min_thinking=cfg.select.math_min_thinking,
        )

    def tokenizer(ctx: StageContext) -> dict[str, Any]:
        texts = []
        for info in ctx.outputs["select"].values():
            for e in load_examples(info["path"]):
                prompt, completion = training_text(
                    e.question, e.thinking or "", e.attempt or "", DEFAULT_SYSTEM
                )
                texts.append(prompt + completion)
        specials = list(dict.fromkeys([*cfg.tokenizer.special_tokens, IM_START, IM_END]))
        tok = build_tokenizer(cfg.tokenizer.model_copy(update={"special_tokens": specials}), texts)
        save_tokenizer(tok, ctx.stage_dir / "tokenizer")
        return {"tokenizer_dir": str(ctx.stage_dir / "tokenizer"), "vocab_size": len(tok)}

    def tok_of(ctx: StageContext) -> Any:
        return reload_tokenizer(cfg.tokenizer, ctx.output("tokenizer", "tokenizer_dir"))

    def base_dir(ctx: StageContext) -> str:
        if cfg.model.pretrained:
            return cfg.model.pretrained
        d = ctx.run_dir / "stages" / "sft" / "base"
        if not (d / "config.json").exists():
            seed_everything(seed)
            tok = tok_of(ctx)
            m = build_causal_lm(
                cfg.model.model_copy(update={"vocab_size": len(tok)}),
                bos_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
            m.save_pretrained(str(d))
            tok.save_pretrained(str(d))
        return str(d)

    def sft(ctx: StageContext) -> dict[str, Any]:
        tok = tok_of(ctx)
        out: dict[str, Any] = {"base": base_dir(ctx)}
        for ab in [a for a in cfg.eval.models if a != "base"]:
            if ab not in ctx.outputs["select"]:
                raise ValueError(f"eval.models lists {ab!r} but select.ablations does not produce it")
            examples = load_examples(ctx.outputs["select"][ab]["path"])
            model = _load(out["base"])
            sft_cfg = cfg.sft
            if ab == "full" and cfg.sft.full_batch_size:  # App. B.4.5: 59K-full uses batch 120
                sft_cfg = cfg.sft.model_copy(
                    update={"train": cfg.sft.train.model_copy(update={"batch_size": cfg.sft.full_batch_size})}
                )
            with MetricsLogger(ctx.stage_dir / ab / "metrics.jsonl", console=False) as lg:
                res = run_sft(model, tok, examples, sft_cfg, ctx.stage_dir / ab, logger=lg)
            out[ab] = res.final_dir
            out[f"{ab}_final_loss"] = res.final_loss
        return out

    def _load(model_dir: str) -> Any:
        import torch
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, cfg.eval.dtype))

    def _generator(model_dir: str, tok: Any) -> Generator:
        if cfg.eval.backend == "vllm":
            from csia.core.infer.vllm_backend import VLLMGenerator

            return VLLMGenerator(
                model_dir, dtype=cfg.eval.dtype, tensor_parallel_size=cfg.eval.tensor_parallel_size, seed=seed
            )
        return HFGenerator(_load(model_dir), tok, batch_size=cfg.eval.batch_size)

    def evaluate(ctx: StageContext) -> dict[str, Any]:
        from csia.s1.eval.grading import extract_answer

        tok = tok_of(ctx)
        items = load_eval_items(cfg)
        by_bench: dict[str, list[EvalItem]] = {}
        for it in items:
            by_bench.setdefault(it.benchmark, []).append(it)
        # D-S1-15: `llm` scores every output with the official processor (rules first, LLM when they cannot
        # decide). Majority voting extracts each sample's answer with the rules (the processor needs the gold
        # answer, which must not steer the vote) and scores the voted answer with the same scorer.
        processor = answer_processor(cfg)
        scorer: Scorer = rule_scorer if processor is None else processor.score
        results: dict[str, Any] = {}
        raw: dict[str, dict[str, dict[str, SettingResult]]] = {}
        for model_name in cfg.eval.models:
            model_dir = ctx.output("sft", model_name)
            gen = _generator(model_dir, tok)
            raw[model_name] = {}
            for bench, its in by_bench.items():
                raw[model_name][bench] = {}
                for setting in cfg.eval.settings:
                    r = evaluate_setting(
                        gen,
                        its,
                        cfg.eval.forcing,
                        setting,
                        scorer,
                        system=cfg.eval.system_prompt,
                        out_path=ctx.stage_dir / model_name / f"{bench}-{setting.name}.jsonl",
                    )
                    raw[model_name][bench][setting.name] = r
                    results.setdefault(model_name, {}).setdefault(bench, {})[setting.name] = r.summary()
            if cfg.eval.majority.enabled and model_name == "base":
                maj = {}
                for bench in cfg.eval.majority.benchmarks:
                    if bench in by_bench:
                        maj[bench] = majority_curve(
                            gen,
                            by_bench[bench],
                            cfg.eval.majority,
                            extract_answer,
                            scorer,
                            system=cfg.eval.system_prompt,
                            seed=seed,
                        )
                results.setdefault("majority_vote", {})[model_name] = maj
        # Table B.11: paired bootstrap of each ablation against s1K on the first setting
        diffs: dict[str, Any] = {}
        first = cfg.eval.settings[0].name
        if "s1k" in raw:
            for ab in raw:
                if ab in ("s1k", "base"):
                    continue
                for bench in raw[ab]:
                    ci = paired_difference(raw[ab][bench][first], raw["s1k"][bench][first])
                    diffs.setdefault(ab, {})[bench] = {"diff": ci.estimate, "ci": [ci.low, ci.high]}
        out: dict[str, Any] = {"results": results, "paired_vs_s1k": diffs}
        if processor is not None:  # how often the processor could not decide and the rules did (D-S1-15)
            out["answer_processor"] = dict(processor.counts)
        return out

    def report(ctx: StageContext) -> dict[str, Any]:
        refs = load_references(REFERENCES)
        rep = Report(f"s1 — {cfg.run.name} (escala {cfg.run.scale.value})")
        res = ctx.output("eval", "results")
        ref_key = {
            "s1k": "s1_32b",
            "base": "qwen25_32b_instruct",
            "random": "1k_random",
            "diverse": "1k_diverse",
            "longest": "1k_longest",
            "full": "59k_full",
        }
        for model_name, benches in res.items():
            if model_name == "majority_vote":
                continue
            for bench, settings in benches.items():
                for sname, r in settings.items():
                    ref = (
                        refs.get(f"{bench}/{ref_key.get(model_name, model_name)}")
                        if sname == "no-forcing"
                        else None
                    )
                    rep.add(
                        f"{bench} — {model_name} — {sname} (pensamiento medio {r['avg_thinking_tokens']:.0f} tok)",
                        Measured(100 * r["accuracy"], "%", ci=(100 * r["ci"][0], 100 * r["ci"][1]), n=r["n"]),
                        ref,
                    )
        for model_name, curves in res.get("majority_vote", {}).items():
            for bench, rows in curves.items():
                for row in rows:
                    rep.add(
                        f"voto mayoritario k={row['k']} — {bench} — {model_name}",
                        Measured(100 * row["accuracy"], "%", n=row["n"]),
                    )
        for ab, benches in ctx.output("eval", "paired_vs_s1k").items():
            for bench, d in benches.items():
                rep.notes.append(
                    f"{ab} − s1K en {bench}: {100 * d['diff']:+.1f} pp, IC 95 % pareado "
                    f"[{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}] (Tabla B.11)."
                )
        sel = ctx.outputs["select"]
        for ab, info in sel.items():
            rep.notes.append(
                f"Selección {ab}: {info['n']} ejemplos, {info.get('n_domains', '—')} dominios, "
                f"{info.get('thinking_tokens', '—')} tokens de pensamiento."
            )
        rep.notes.append(
            f"Embudo: datos {ctx.outputs['data']['n']} → descontaminación {ctx.outputs['decontam']['n']}"
            f" → calidad {ctx.outputs['quality']['n']} → dificultad {ctx.outputs['difficulty']['n']}"
            " (memoria: 59.029 → 54.116 → 51.581 → 24.496, App. B.4.2)."
        )
        if cfg.run.scale.value != "paper":
            rep.notes.append(
                "Escala distinta de `paper`: las referencias son de Qwen2.5-32B-Instruct / s1-32B y no "
                "son comparables con esta ejecución."
            )
        out_dir = run_dir / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.md").write_text(rep.to_markdown(), encoding="utf-8")
        summary = {k: ctx.outputs[k] for k in ("data", "decontam", "quality", "difficulty", "select", "eval")}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return {"report": str(out_dir / "report.md")}

    def overlap_check(ctx: StageContext) -> dict[str, Any]:
        """App. B.4.4: re-check that no selected question overlaps the evaluation benchmarks."""
        bench = ["synthetic"] if cfg.data.source == "synthetic" else [b for b in cfg.decontam.benchmarks]
        eval_q = [it.question for it in load_eval_items(cfg, list(bench))] if cfg.decontam.enabled else []
        found = {
            ab: overlapping(load_examples(info["path"]), eval_q, n=cfg.decontam.ngram)
            for ab, info in ctx.outputs["select"].items()
        }
        bad = {k: v for k, v in found.items() if v}
        if bad:
            raise ValueError(f"selected questions overlap the evaluation benchmarks: {bad}")
        return {"overlaps": 0}

    c = cfg.model_dump(mode="json")
    stages = [
        Stage("data", data, c["data"]),
        Stage("decontam", decontam, c["decontam"]),
        Stage("traces", traces, {"teacher": c["teacher"]}),
        Stage(
            "quality",
            quality,
            {"q": c["filters"]["quality"], "tok": c["filters"]["length_tokenizer"], "t": c["tokenizer"]},
        ),
        Stage("difficulty", difficulty, {"solvers": c["filters"]["solvers"], "judge": c["filters"]["judge"]}),
        Stage("domains", domains, c["domains"]),
        Stage("select", select_stage, c["select"]),
        Stage("overlap_check", overlap_check, None),
        Stage("tokenizer", tokenizer, c["tokenizer"]),
        Stage("sft", sft, {"sft": c["sft"], "model": c["model"], "models": c["eval"]["models"]}),
        Stage("eval", evaluate, c["eval"]),
        Stage("report", report, {"scale": c["run"]["scale"]}),
    ]
    return Pipeline(run_dir, stages)
