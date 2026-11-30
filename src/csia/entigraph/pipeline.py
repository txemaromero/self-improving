"""End-to-end EntiGraph experiment as a resumable pipeline (``csia entigraph run``).

Stages: data → synth → tokenizer → pack → base → cpt → instruct → eval_qa → analysis → report.
Each stage is skipped on ``--resume`` when it already finished with the same configuration
(:mod:`csia.core.pipeline`). Paid LLM calls happen only in ``synth``, after a cost estimate that must be
confirmed with ``--yes`` above ``cost.confirm_threshold_usd``.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from csia.core.data import ShardedJsonlWriter, read_sharded_jsonl
from csia.core.eval import Measured, Report, load_references
from csia.core.infer import Generator, HFGenerator
from csia.core.llm import CostEstimate, LLMClient, confirm_cost, estimate_tokens
from csia.core.logging import MetricsLogger
from csia.core.models import build_causal_lm, save_tokenizer
from csia.core.pipeline import Pipeline, Stage, StageContext
from csia.core.repro import derive_seed, seed_everything
from csia.core.train import PackedBlockSource, Trainer
from csia.entigraph.analysis import export_sample, ngram_overlap_percent, synthetic_by_doc
from csia.entigraph.config import EntiGraphRunConfig
from csia.entigraph.data import (
    Corpus,
    check_counts,
    download_coursera,
    download_quality,
    load_coursera,
    load_generic_corpus,
    load_quality,
    make_fixture_corpus,
)
from csia.entigraph.data.redpajama import iter_replay_texts
from csia.entigraph.data.ultrachat import iter_conversations
from csia.entigraph.eval.closed_book_qa import evaluate_closed_book_qa
from csia.entigraph.eval.rag import estimate_rag_cost, run_rag_eval
from csia.entigraph.eval.summarization import estimate_judge_cost, run_summarization_eval
from csia.entigraph.synth import (
    EntiGraphGenerator,
    estimate_entigraph_cost,
    qa_sft_synthesizer,
    rephrase_synthesizer,
)
from csia.entigraph.synth.released import materialize_released_corpus
from csia.entigraph.train.cpt import (
    REPLAY,
    build_tokenizer,
    pack_texts,
    raw_texts,
    reload_tokenizer,
    run_cpt,
    synthetic_texts,
)
from csia.entigraph.train.instruct import run_instruct

log = logging.getLogger(__name__)

REFERENCES = Path(__file__).with_name("references.yaml")
PARAGRAPH = "\n\n"
STAGES = (
    "data",
    "synth",
    "tokenizer",
    "pack",
    "base",
    "cpt",
    "instruct",
    "eval_qa",
    "eval_rag",
    "eval_summarization",
    "analysis",
    "report",
)


# --------------------------------------------------------------------------- data
def load_corpus(cfg: EntiGraphRunConfig) -> Corpus:
    d = cfg.data
    if d.source == "fixture":
        corpus = make_fixture_corpus(d.fixture_articles, d.fixture_questions, seed=cfg.run.seed)
    elif d.source == "quality":
        directory = d.path or (download_quality(Path(d.cache_dir) / "quality") if d.download else None)
        if directory is None:
            raise FileNotFoundError("data.source=quality needs data.path or data.download=true")
        corpus = load_quality(directory)
    elif d.source == "coursera":
        path = d.path or (download_coursera(Path(d.cache_dir) / "coursera") if d.download else None)
        if path is None:
            raise FileNotFoundError("data.source=coursera needs data.path or data.download=true")
        corpus = load_coursera(path)
    else:
        if not d.path:
            raise ValueError("data.source=generic needs data.path")
        corpus = load_generic_corpus(d.path, default_author=d.default_author, default_year=d.default_year)
    if d.max_articles is not None:
        corpus = Corpus(corpus.name, corpus.articles[: d.max_articles])
    return corpus


def _client(cfg: EntiGraphRunConfig, llm: Any = None) -> LLMClient:
    llm_cfg = llm or cfg.llm
    if llm_cfg.backend == "mock":
        import csia.entigraph.mock  # noqa: F401 - registers the EntiGraph responders
    return LLMClient.from_config(llm_cfg, cfg.cost)


def _subsample(corpus_dir: str, n_tokens: int, out_dir: Path, seed: int) -> tuple[str, int, int]:
    """Uniform subsample without replacement of synthetic texts up to ``n_tokens`` (Fig. 2.2 grid)."""
    records = list(read_sharded_jsonl(corpus_dir))
    random.Random(derive_seed(seed, "scale-subsample", n_tokens)).shuffle(records)
    kept, total = [], 0
    for r in records:
        if total >= n_tokens:
            break
        kept.append(r)
        total += estimate_tokens(r["text"])
    target = out_dir / "corpus"
    with ShardedJsonlWriter(target, metadata={"subsample_tokens": n_tokens}) as w:
        w.write_many(kept)
    return str(target), len(kept), total


def _model_from(path: str, dtype: str = "float32") -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype))


def _generator(cfg: EntiGraphRunConfig, model_dir: str, tokenizer: Any) -> Generator:
    if cfg.eval.backend == "vllm":
        from csia.core.infer.vllm_backend import VLLMGenerator

        return VLLMGenerator(
            model_dir,
            dtype=cfg.eval.dtype,
            tensor_parallel_size=cfg.eval.tensor_parallel_size,
            seed=cfg.run.seed,
        )
    return HFGenerator(_model_from(model_dir, cfg.eval.dtype), tokenizer, batch_size=cfg.eval.qa.batch_size)


def _replay_texts(cfg: EntiGraphRunConfig) -> Iterator[str]:
    return iter_replay_texts(cfg.replay, cfg.run.seed)


# --------------------------------------------------------------------------- pipeline
def build_pipeline(cfg: EntiGraphRunConfig, run_dir: str | Path, *, yes: bool = False) -> Pipeline:
    run_dir = Path(run_dir)
    seed = cfg.run.seed

    def data(ctx: StageContext) -> dict[str, Any]:
        corpus = load_corpus(cfg)
        path = ctx.stage_dir / "corpus.jsonl"
        corpus.save(path)
        problems = check_counts(corpus) if cfg.data.source == "quality" else []
        for p in problems:
            log.warning("QuALITY count check: %s (DECISIONS D-EG-10)", p)
        return {
            "corpus_path": str(path),
            "n_articles": len(corpus),
            "n_questions": corpus.n_questions(),
            "count_problems": problems,
        }

    def corpus_of(ctx: StageContext) -> Corpus:
        return Corpus.load(ctx.output("data", "corpus_path"), name=cfg.data.source)

    def synth_estimate() -> CostEstimate:
        s = cfg.synth
        if s.method not in ("entigraph", "rephrase", "qa_sft"):
            return CostEstimate(usd=0.0)
        try:
            corpus = load_corpus(
                cfg.model_copy(update={"data": cfg.data.model_copy(update={"download": False})})
            )
        except (FileNotFoundError, ValueError):
            return CostEstimate(0, 0, 0, None)
        client = _client(cfg)
        if s.method == "entigraph":
            return estimate_entigraph_cost(corpus, client, s.entigraph)
        syn = (
            rephrase_synthesizer(client, s.rephrase, run_dir / "tmp")
            if s.method == "rephrase"
            else qa_sft_synthesizer(client, s.qa_sft, run_dir / "tmp")
        )
        return syn.estimate(corpus)

    def synth(ctx: StageContext) -> dict[str, Any]:
        s = cfg.synth
        corpus = corpus_of(ctx)
        out: dict[str, Any] = {"method": s.method}
        if s.method in ("entigraph", "rephrase", "qa_sft"):
            client = _client(cfg)
            if s.method == "entigraph":
                confirm_cost(
                    estimate_entigraph_cost(corpus, client, s.entigraph), cfg.cost.confirm_threshold_usd, yes
                )
                res = EntiGraphGenerator(client, s.entigraph, ctx.stage_dir, seed=seed).run(corpus)
                out.update(res.to_json())
            else:
                syn = (
                    rephrase_synthesizer(client, s.rephrase, ctx.stage_dir)
                    if s.method == "rephrase"
                    else qa_sft_synthesizer(client, s.qa_sft, ctx.stage_dir)
                )
                confirm_cost(syn.estimate(corpus), cfg.cost.confirm_threshold_usd, yes)
                out.update(syn.run(corpus).to_json())
            out["llm_usage"] = client.summary()
        elif s.method == "raw":
            target = ctx.stage_dir / "corpus"
            with ShardedJsonlWriter(target, metadata={"method": "raw"}) as w:
                for a in corpus:
                    w.write({"doc": a.uid, "kind": "raw", "text": a.content})
            out.update(
                corpus_dir=str(target),
                n_texts=len(corpus),
                synthetic_tokens=sum(estimate_tokens(a.content) for a in corpus),
            )
        elif s.method == "released":
            r = s.released
            cdir, n = materialize_released_corpus(
                ctx.stage_dir,
                hf_id=r.hf_id,
                split=r.split,
                text_field=r.text_field,
                max_records=r.max_records,
            )
            out.update(corpus_dir=cdir, n_texts=n)
        else:
            if not s.corpus_dir:
                raise ValueError("synth.method=existing needs synth.corpus_dir")
            out.update(corpus_dir=s.corpus_dir)
        if s.subsample_tokens is not None:
            cdir, n, tokens = _subsample(
                out["corpus_dir"], s.subsample_tokens, ctx.stage_dir / "subsample", seed
            )
            out.update(
                corpus_dir=cdir, n_texts=n, synthetic_tokens=tokens, subsample_tokens=s.subsample_tokens
            )
        return out

    def tokenizer(ctx: StageContext) -> dict[str, Any]:
        corpus = corpus_of(ctx)

        def texts() -> Iterator[str]:
            yield from raw_texts(corpus)
            yield from synthetic_texts(ctx.output("synth", "corpus_dir"))
            for i, t in enumerate(_replay_texts(cfg)):
                if i >= 2_000:
                    break
                yield t

        tok = build_tokenizer(cfg.tokenizer, texts())
        save_tokenizer(tok, ctx.stage_dir / "tokenizer")
        return {"tokenizer_dir": str(ctx.stage_dir / "tokenizer"), "vocab_size": len(tok)}

    def tok_of(ctx: StageContext) -> Any:
        return reload_tokenizer(cfg.tokenizer, ctx.output("tokenizer", "tokenizer_dir"))

    def pack(ctx: StageContext) -> dict[str, Any]:
        tok = tok_of(ctx)
        syn = pack_texts(synthetic_texts(ctx.output("synth", "corpus_dir")), tok, ctx.stage_dir / "synthetic")
        out: dict[str, Any] = {
            "synthetic_bin": str(ctx.stage_dir / "synthetic"),
            "synthetic_tokens": syn.n_tokens,
        }
        if cfg.cpt.mixture.get(REPLAY, 0.0) > 0 or cfg.base_pretrain.enabled:
            rep = pack_texts(
                _replay_texts(cfg), tok, ctx.stage_dir / "replay", max_tokens=cfg.replay.max_tokens
            )
            out.update(replay_bin=str(ctx.stage_dir / "replay"), replay_tokens=rep.n_tokens)
        return out

    def base(ctx: StageContext) -> dict[str, Any]:
        if cfg.model.pretrained:
            return {"model_dir": cfg.model.pretrained, "pretrained": True}
        seed_everything(seed)
        tok = tok_of(ctx)
        model = build_causal_lm(
            cfg.model.model_copy(update={"vocab_size": len(tok)}),
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        out: dict[str, Any] = {"pretrained": False}
        if cfg.base_pretrain.enabled:
            replay_bin = ctx.outputs["pack"].get("replay_bin")
            if replay_bin is None:
                raise ValueError("base_pretrain needs replay data")
            from csia.core.data import PackedDataset

            src = PackedBlockSource("replay", PackedDataset(replay_bin), cfg.base_pretrain.train.seq_len)
            with MetricsLogger(ctx.stage_dir / "metrics.jsonl", console=False) as lg:
                res = Trainer(
                    model, cfg.base_pretrain.train, {"replay": src}, ctx.stage_dir, tokenizer=tok, logger=lg
                ).train()
            out.update(model_dir=res.final_dir, final_loss=res.final_loss)
        else:
            model.save_pretrained(str(ctx.stage_dir / "final"))
            tok.save_pretrained(str(ctx.stage_dir / "final"))
            out["model_dir"] = str(ctx.stage_dir / "final")
        return out

    def cpt(ctx: StageContext) -> dict[str, Any]:
        tok = tok_of(ctx)
        model = _model_from(ctx.output("base", "model_dir"))
        pk = ctx.outputs["pack"]
        with MetricsLogger(ctx.stage_dir / "metrics.jsonl", wandb=cfg.run.wandb, run_name=cfg.run.name) as lg:
            res = run_cpt(
                model, tok, pk["synthetic_bin"], pk.get("replay_bin"), cfg.cpt, ctx.stage_dir, logger=lg
            )
        return {
            "model_dir": res.final_dir,
            "steps": res.steps,
            "tokens_seen": res.tokens_seen,
            "tokens_by_source": res.tokens_by_source,
            "initial_loss": res.losses[0][1] if res.losses else None,
            "final_loss": res.final_loss,
            "tokens_per_s": res.tokens_per_s,
        }

    def instruct(ctx: StageContext) -> dict[str, Any]:
        if not cfg.instruct.enabled:
            return {"enabled": False}
        tok = tok_of(ctx)
        model = _model_from(ctx.output("cpt", "model_dir"))
        convs = list(iter_conversations(cfg.instruct.data, seed))
        with MetricsLogger(ctx.stage_dir / "metrics.jsonl", console=False) as lg:
            res = run_instruct(model, tok, convs, cfg.instruct.train, ctx.stage_dir, logger=lg)
        return {"enabled": True, "model_dir": res.final_dir, "final_loss": res.final_loss}

    def eval_qa(ctx: StageContext) -> dict[str, Any]:
        tok = tok_of(ctx)
        corpus = corpus_of(ctx)
        dirs = {
            "base": ctx.output("base", "model_dir"),
            "cpt": ctx.output("cpt", "model_dir"),
            "instruct": ctx.outputs["instruct"].get("model_dir"),
        }
        results: dict[str, Any] = {}
        for name in cfg.eval.models:
            if dirs.get(name) is None:
                log.warning("eval: model %s not available, skipped", name)
                continue
            gen = _generator(cfg, dirs[name], tok)
            res = evaluate_closed_book_qa(
                gen,
                corpus,
                cfg.eval.qa,
                task=cfg.eval.task,
                validation_fraction=cfg.data.validation_fraction,
                split_seed=cfg.data.split_seed,
                out_path=ctx.stage_dir / f"{name}_questions.jsonl",
            )
            results[name] = res.summary()
        return {"qa": results}

    def model_dirs(ctx: StageContext) -> dict[str, str | None]:
        return {
            "base": ctx.output("base", "model_dir"),
            "cpt": ctx.output("cpt", "model_dir"),
            "instruct": ctx.outputs["instruct"].get("model_dir"),
        }

    def eval_rag(ctx: StageContext) -> dict[str, Any]:
        rcfg = cfg.eval.rag
        if not rcfg.enabled:
            return {"enabled": False}
        corpus = corpus_of(ctx)
        confirm_cost(
            estimate_rag_cost(
                corpus, rcfg, validation_fraction=cfg.data.validation_fraction, split_seed=cfg.data.split_seed
            ),
            cfg.cost.confirm_threshold_usd,
            yes,
        )
        tok = tok_of(ctx)
        dirs = model_dirs(ctx)
        results: dict[str, Any] = {}
        for name in rcfg.models:
            if dirs.get(name) is None:
                log.warning("rag: model %s not available, skipped", name)
                continue
            res = run_rag_eval(
                _generator(cfg, str(dirs[name]), tok),
                corpus,
                rcfg,
                ctx.stage_dir / name,
                cfg.data.validation_fraction,
                cfg.data.split_seed,
            )
            results[name] = res.summary()
        return {"enabled": True, "rag": results}

    def eval_summarization(ctx: StageContext) -> dict[str, Any]:
        scfg = cfg.eval.summarization
        if not scfg.enabled:
            return {"enabled": False}
        model_dir = model_dirs(ctx).get(scfg.model)
        if model_dir is None:
            raise ValueError(f"summarization needs the {scfg.model!r} model (enable instruct tuning)")
        corpus = corpus_of(ctx)
        if scfg.human == "fixture":
            # smoke only: a placeholder "human summary" so the judge pipeline can run end to end
            human = {a.uid: a.text.split(PARAGRAPH)[0] for a in corpus}
        else:
            from csia.entigraph.data.squality import download_squality, human_summaries, load_squality

            sq_dir = scfg.squality_dir or (
                str(download_squality(Path(cfg.data.cache_dir) / "squality", version=scfg.squality_version))
                if cfg.data.download
                else None
            )
            if sq_dir is None:
                raise FileNotFoundError(
                    "summarization.human=squality needs squality_dir or data.download=true"
                )
            human = human_summaries(load_squality(sq_dir), corpus.articles)
        judge = _client(cfg, cfg.judge_llm)
        if cfg.judge_llm.backend == "mock":
            import csia.entigraph.eval.judge_mock  # noqa: F401 - registers the judge responders
        confirm_cost(
            estimate_judge_cost(corpus.articles, human, scfg, model=cfg.judge_llm.model, prices=judge.prices),
            cfg.cost.confirm_threshold_usd,
            yes,
        )
        tok = tok_of(ctx)
        res = run_summarization_eval(
            _generator(cfg, str(model_dir), tok), tok, corpus.articles, human, judge, scfg, ctx.stage_dir
        )
        return {"enabled": True, "model": scfg.model, "human": scfg.human, "summarization": res.summary()}

    def analysis(ctx: StageContext) -> dict[str, Any]:
        out: dict[str, Any] = {}
        corpus = corpus_of(ctx)
        corpus_dir = ctx.output("synth", "corpus_dir")
        if cfg.analysis.lexical and cfg.synth.method != "raw":
            tok = tok_of(ctx)
            overlap = ngram_overlap_percent(
                synthetic_by_doc(corpus_dir),
                {a.uid: a.text for a in corpus},
                lambda t: tok(t, add_special_tokens=False)["input_ids"],
                ns=cfg.analysis.lexical_ns,
                n_articles=cfg.analysis.lexical_articles,
                seed=seed,
            )
            out["lexical_overlap_percent"] = {str(k): v for k, v in overlap.items()}
        if cfg.analysis.factuality_export and cfg.synth.method != "raw":
            n = export_sample(
                corpus_dir,
                ctx.stage_dir / "factuality_sample.csv",
                n=cfg.analysis.factuality_sentences,
                seed=seed,
                articles={a.uid: a.text for a in corpus},
            )
            out["factuality_csv"] = str(ctx.stage_dir / "factuality_sample.csv")
            out["factuality_sentences"] = n
        return out

    def report(ctx: StageContext) -> dict[str, Any]:
        refs = load_references(REFERENCES)
        method = cfg.synth.method
        rep = Report(f"EntiGraph — {cfg.run.name} (escala {cfg.run.scale.value}, síntesis: {method})")
        ref_for = {
            "base": refs["quality_qa/llama3_8b_base"],
            "cpt": refs["quality_qa/entigraph_cpt_455m"]
            if method in ("entigraph", "released", "existing")
            else refs["quality_qa/raw_cpt"]
            if method == "raw"
            else None,
        }
        if cfg.eval.task == "coursera":
            ref_for = {"base": refs["coursera/llama3_8b_base"], "cpt": refs["coursera/entigraph_cpt_32m"]}
        for name, r in ctx.output("eval_qa", "qa").items():
            rep.add(
                f"QA libro cerrado ({cfg.eval.task}) — {name}",
                Measured(
                    100 * r["accuracy"], "%", ci=(100 * r["ci_low"], 100 * r["ci_high"]), n=r["n_questions"]
                ),
                ref_for.get(name),
            )
            rep.notes.append(
                f"{name}: tasa de muestras sin respuesta válida {r['parse_error_rate']:.3f}; "
                f"preguntas sin ninguna muestra válida {r['no_valid_rate']:.3f}."
            )
        rag = ctx.outputs["eval_rag"].get("rag", {})
        rag_ref = {
            "base": (refs["rag/llama3_base_rag_acc"], refs["rag/llama3_base_rag_recall8"]),
            "cpt": (refs["rag/entigraph_cpt_rag_acc"], refs["rag/entigraph_cpt_rag_recall8"]),
        }
        for name, r in rag.items():
            t = r["test"]
            ref_acc, ref_rec = rag_ref.get(name, (None, None))
            rep.add(
                f"RAG libro abierto (test) — {name}",
                Measured(
                    100 * t["accuracy"], "%", ci=(100 * t["ci_low"], 100 * t["ci_high"]), n=t["n_questions"]
                ),
                ref_acc,
            )
            rec = r.get("recall_at_8")
            if rec is not None:
                rep.add(f"RAG Recall@8 — {name}", Measured(100 * rec, "%"), ref_rec)
            if "oracle" in r:
                o = r["oracle"]["test"]
                rep.add(f"Oracle RAG (test) — {name}", Measured(100 * o["accuracy"], "%", n=o["n_questions"]))
            rep.notes.append(f"RAG {name}: mejor configuración en validación {r['best']}.")
        summ = ctx.outputs["eval_summarization"]
        if summ.get("enabled"):
            for length, m in summ["summarization"]["by_length"].items():
                for metric in ("salient", "false"):
                    v = m[f"{metric}_claims"]
                    ci = tuple(v["ci"]) if v.get("ci") else None
                    label = (
                        f"Resumen {length}: afirmaciones {'salientes' if metric == 'salient' else 'falsas'} "
                        f"/ humano — {summ['model']}"
                    )
                    ref = refs.get(f"summary/entigraph_{length}_{metric}")
                    if v["n_articles"] == 0 or v["value"] != v["value"]:  # NaN: no article had a usable ratio
                        rep.add(label, None, ref)
                        rep.notes.append(
                            f"{label}: ningún artículo con recuento humano > 0 (política "
                            f"`zero_human_count`={cfg.eval.summarization.zero_human_count})."
                        )
                    else:
                        rep.add(label, Measured(v["value"], "", ci=ci, n=v["n_articles"]), ref)
            if summ["human"] == "fixture":
                rep.notes.append(
                    "Resúmenes: el resumen «humano» es un sustituto de prueba (primer párrafo); "
                    "los cocientes no tienen significado (solo `smoke`)."
                )
        lex = ctx.outputs["analysis"].get("lexical_overlap_percent", {})
        key = "entigraph" if method in ("entigraph", "released", "existing") else method
        for n, v in lex.items():
            rep.add(f"Solapamiento léxico n={n}", Measured(v, "%"), refs.get(f"lexical/{key}_n{n}"))
        c = ctx.outputs["cpt"]
        rep.add(
            "CPT: tokens/s", Measured(c["tokens_per_s"], " tok/s"), refs["throughput/tokens_per_s_8xh100"]
        )
        rep.notes.append(
            f"Tokens sintéticos: {ctx.outputs['synth'].get('synthetic_tokens')} (estimados); empaquetados: "
            f"{ctx.outputs['pack']['synthetic_tokens']}. Pérdida CPT {c['initial_loss']} → {c['final_loss']}."
        )
        if cfg.run.scale.value != "paper":
            rep.notes.append(
                "Escala distinta de `paper`: las referencias son de Llama 3 8B con GPT-4-Turbo y "
                "no son comparables con esta ejecución; se muestran solo como contexto."
            )
        out_dir = run_dir / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.md").write_text(rep.to_markdown(), encoding="utf-8")
        summary = {
            "qa": ctx.output("eval_qa", "qa"),
            "rag": rag,
            "summarization": summ,
            "lexical": lex,
            "cpt": c,
            "synth": ctx.outputs["synth"],
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return {"report": str(out_dir / "report.md"), "summary": str(out_dir / "summary.json")}

    stage_cfg = cfg.model_dump(mode="json")
    stages = [
        Stage("data", data, stage_cfg["data"]),
        Stage(
            "synth", synth, {"synth": stage_cfg["synth"], "llm": stage_cfg["llm"]}, estimate=synth_estimate
        ),
        Stage("tokenizer", tokenizer, {"tok": stage_cfg["tokenizer"], "replay": stage_cfg["replay"]}),
        Stage(
            "pack",
            pack,
            {
                "replay": stage_cfg["replay"],
                "mix": stage_cfg["cpt"]["mixture"],
                "base": stage_cfg["base_pretrain"]["enabled"],
            },
        ),
        Stage("base", base, {"model": stage_cfg["model"], "base": stage_cfg["base_pretrain"], "seed": seed}),
        Stage("cpt", cpt, stage_cfg["cpt"]),
        Stage("instruct", instruct, stage_cfg["instruct"]),
        Stage("eval_qa", eval_qa, {"eval": stage_cfg["eval"], "data": stage_cfg["data"]}),
        Stage(
            "eval_rag",
            eval_rag,
            {
                "rag": stage_cfg["eval"]["rag"],
                "data": stage_cfg["data"],
                "backend": stage_cfg["eval"]["backend"],
            },
        ),
        Stage(
            "eval_summarization",
            eval_summarization,
            {
                "summ": stage_cfg["eval"]["summarization"],
                "judge": stage_cfg["judge_llm"],
                "backend": stage_cfg["eval"]["backend"],
            },
        ),
        Stage("analysis", analysis, stage_cfg["analysis"]),
        Stage("report", report, {"scale": stage_cfg["run"]["scale"]}),
    ]
    return Pipeline(run_dir, stages)
