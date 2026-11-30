"""End-to-end SBP experiment as a resumable pipeline (``csia sbp …``).

Stages::

    pool → tokenizer → split → pack → baseline → oracle → pairing → synth_tune → mideval → synthesize
         → sbp → eval → analysis → report [→ pair_bins → random_pairs]

* ``pair_bins`` and ``random_pairs`` (App. B.1.1 Fig. B.2, App. B.1.3 Table B.1) run only with
  ``csia sbp pair-analysis``, so ``csia sbp run`` keeps its stages and cost.
* ``baseline``/``oracle``/``sbp`` train on compute-matched streams (:mod:`csia.sbp.train.compute_matched`):
  identical step counts and tokens, synthetic documents never repeated (§3.4.2).
* The synthesizer starts from the ``baseline`` checkpoint and only this run's synthesizer generates
  training data (no distillation, §3.2; provenance files, DECISIONS D-SBP-16).
* ``mideval`` blocks ``synthesize`` when the judged sample is below the thresholds (Ap. B.2.3, D-SBP-3).
* External LLMs appear only as judges in ``mideval`` and ``analysis``; their cost is estimated and
  confirmed (``--yes`` above ``cost.confirm_threshold_usd``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from csia.core.data import Manifest, PackedDataset, read_sharded_jsonl
from csia.core.eval import load_references
from csia.core.infer import Generator, HFGenerator
from csia.core.logging import MetricsLogger
from csia.core.models import build_tokenizer, reload_tokenizer, save_tokenizer
from csia.core.pipeline import Pipeline, Stage, StageContext
from csia.core.repro import stable_hash
from csia.sbp.config import SBPRunConfig
from csia.sbp.data.dclm import build_pool, iter_texts, split_pool
from csia.sbp.model.llama_qknorm import build_model
from csia.sbp.synth.format import SEP
from csia.sbp.synth.generate import synthesize
from csia.sbp.synth.provenance import require_provenance, write_provenance
from csia.sbp.synth.synthesizer_tune import load_pairs, run_synth_tune
from csia.sbp.train.compute_matched import MixtureConfig
from csia.sbp.train.pretrain import pack_texts, run_pretrain

log = logging.getLogger(__name__)
REFERENCES = Path(__file__).with_name("references.yaml")


def dataset_hash(directory: str | Path) -> str:
    """Hash of a sharded JSONL dataset (its shard checksums)."""
    m = Manifest.load(Path(directory))
    return stable_hash([s.sha256 for s in m.shards])


def load_model(model_dir: str | Path, *, dtype: str = "float32", min_positions: int | None = None) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=getattr(torch, dtype))
    if min_positions is not None and model.config.max_position_embeddings < min_positions:
        model.config.max_position_embeddings = min_positions  # RoPE extrapolates (§3.4.1: 4,096 → 8,192)
    return model


def _take(texts: Any, n: int) -> Any:
    for i, t in enumerate(texts):
        if i >= n:
            return
        yield t


def synth_arm_name(tokens: int) -> str:
    return f"sbp-{tokens}"


def describe_plan(cfg: SBPRunConfig) -> str:
    """Budgets of every arm, computed from the config alone (``--dry-run``)."""
    from csia.sbp.model.llama_qknorm import count_parameters_analytically

    pt = cfg.pretrain
    tr = pt.train
    tps = tr.seq_len * tr.batch_size
    steps = pt.budget_tokens // tps
    d_pre = cfg.data.split.d_pretrain_tokens
    lines = [
        f"model: {cfg.arch.size}, ≈{count_parameters_analytically(cfg.arch) / 1e6:.1f}M parameters "
        f"(vocab {cfg.arch.vocab_size}; the trained tokenizer's size is used at run time)",
        f"tokens per step: {tr.batch_size} × {tr.seq_len} = {tps:,}; steps per arm: {steps:,} "
        f"({steps * tps:,} tokens, identical for every arm, §3.4.2)",
        f"D_pretrain: {d_pre:,} tokens; oracle pool: {cfg.data.split.oracle_tokens:,} tokens",
    ]
    total = steps * tps
    for arm in pt.arms:
        if arm == "baseline":
            lines.append(f"baseline: D_pretrain repeated ≈{total / d_pre:.2f}×")
        elif arm == "oracle" and cfg.data.split.oracle_tokens:
            lines.append(f"oracle: unique pool repeated ≈{total / cfg.data.split.oracle_tokens:.2f}×")
        elif arm == "sbp":
            for s in dict.fromkeys([pt.synth_tokens, *pt.sweep_synth_tokens]):
                lines.append(
                    f"{'sbp' if s == pt.synth_tokens else synth_arm_name(s)}: {s:,} synthetic tokens "
                    f"({100 * s / total:.1f} %, never repeated) + D_pretrain repeated ≈{(total - s) / d_pre:.2f}×"
                )
    lines.append(
        f"judge LLM: backend={cfg.judge.backend}, model={cfg.judge.model} (mideval and analysis only; "
        "the cost is estimated and confirmed in those stages)"
    )
    return "\n".join(lines)


def build_pipeline(
    cfg: SBPRunConfig, run_dir: str | Path, *, yes: bool = False, appendix: bool = False
) -> Pipeline:
    """The SBP pipeline. ``appendix`` appends, after ``report``, the analyses of App. B.1.1 and B.1.3
    (``csia sbp pair-analysis``): the Fig. B.2 per-bin judge and the random-pairs ablation of Table B.1."""
    from csia.sbp.analysis.config import run_analysis, run_mideval
    from csia.sbp.eval.config import evaluate_models

    run_dir = Path(run_dir)
    seed = cfg.run.seed
    pt = cfg.pretrain

    def tok_of(ctx: StageContext) -> Any:
        return reload_tokenizer(cfg.tokenizer, ctx.output("tokenizer", "dir"))

    def sep_id(tok: Any) -> int:
        i = tok.convert_tokens_to_ids(SEP)
        if i is None or i == tok.unk_token_id:
            raise ValueError(f"the tokenizer has no {SEP!r} token")
        return int(i)

    # ------------------------------------------------------------------ data
    def pool(ctx: StageContext) -> dict[str, Any]:
        out = ctx.stage_dir / "pool"
        stats = build_pool(cfg.data.corpus, out, seed=seed)
        return {"dir": str(out), **stats}

    def tokenizer(ctx: StageContext) -> dict[str, Any]:
        texts = _take(iter_texts(ctx.output("pool", "dir")), cfg.data.tokenizer_train_docs)
        tok = build_tokenizer(cfg.tokenizer, texts)
        out = ctx.stage_dir / "tokenizer"
        save_tokenizer(tok, out)
        return {"dir": str(out), "vocab_size": len(tok)}

    def split(ctx: StageContext) -> dict[str, Any]:
        tok = tok_of(ctx)
        out = {k: ctx.stage_dir / k for k in ("d_pretrain", "oracle", "heldout")}
        info = split_pool(ctx.output("pool", "dir"), tok, cfg.data.split, out, seed=seed)
        dirs = {k: str(v) for k, v in out.items() if (v / "manifest.json").exists()}
        return {**info, "dirs": dirs, "d_pretrain_hash": dataset_hash(out["d_pretrain"])}

    def pack(ctx: StageContext) -> dict[str, Any]:
        tok = tok_of(ctx)
        res: dict[str, Any] = {}
        for name, d in ctx.output("split", "dirs").items():
            stats = pack_texts(iter_texts(d), tok, ctx.stage_dir / name)
            res[name] = {"bin": str(ctx.stage_dir / name), "docs": stats.n_docs, "tokens": stats.n_tokens}
        return res

    # ------------------------------------------------------------------ pretraining arms
    def _pretrain(
        ctx: StageContext, arm: str, real: str, synth_tokens: int, synth_bin: str | None
    ) -> dict[str, Any]:
        tok = tok_of(ctx)
        model = build_model(
            cfg.arch.model_copy(update={"vocab_size": len(tok)}),
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        mix = MixtureConfig(budget_tokens=pt.budget_tokens, synth_tokens=synth_tokens)
        h = ctx.output("split", "d_pretrain_hash")
        with MetricsLogger(ctx.stage_dir / arm / "metrics.jsonl", console=False) as lg:
            res, summary = run_pretrain(
                model,
                tok,
                arm,
                mix,
                pt.train,
                real,
                ctx.stage_dir / arm,
                synthetic_bin=synth_bin,
                d_pretrain_hash=h,
                logger=lg,
            )
        snaps = sorted(str(p) for p in (ctx.stage_dir / arm / "snapshots").glob("step-*"))
        return {
            "final_dir": res.final_dir,
            "final_loss": res.final_loss,
            "tokens_seen": res.tokens_seen,
            "tokens_by_source": res.tokens_by_source,
            "mixture": summary,
            "snapshots": snaps,
        }

    def baseline(ctx: StageContext) -> dict[str, Any]:
        return _pretrain(ctx, "baseline", ctx.outputs["pack"]["d_pretrain"]["bin"], 0, None)

    def oracle(ctx: StageContext) -> dict[str, Any]:
        if "oracle" not in pt.arms:
            return {"skipped": True}
        if "oracle" not in ctx.outputs["pack"]:
            raise ValueError("the oracle arm needs data.split.oracle_tokens > 0")
        return _pretrain(ctx, "oracle", ctx.outputs["pack"]["oracle"]["bin"], 0, None)

    # ------------------------------------------------------------------ SBP steps 1–3
    def pairing(ctx: StageContext) -> dict[str, Any]:
        if "sbp" not in pt.arms:
            return {"skipped": True}
        from csia.sbp.pairing.pipeline import run_pairing

        res = run_pairing(ctx.output("split", "dirs")["d_pretrain"], ctx.stage_dir, cfg.pairing)
        return res.to_dict()

    def synth_tune(ctx: StageContext) -> dict[str, Any]:
        if "sbp" not in pt.arms:
            return {"skipped": True}
        tok = tok_of(ctx)
        base_dir = ctx.output("baseline", "final_dir")
        h = ctx.output("split", "d_pretrain_hash")
        require_provenance(base_dir, roles=("baseline",), d_pretrain_hash=h)  # no distillation (D-SBP-16)
        model = load_model(base_dir, min_positions=cfg.synth_tune.train.seq_len)
        pairs = load_pairs(ctx.output("pairing", "pairs_path"), max_pairs=cfg.synth_tune.max_pairs)
        docs = PackedDataset(ctx.outputs["pack"]["d_pretrain"]["bin"])
        with MetricsLogger(ctx.stage_dir / "metrics.jsonl", console=False) as lg:
            res, snaps = run_synth_tune(
                model, tok, docs, pairs, cfg.synth_tune.train, ctx.stage_dir, sep_id=sep_id(tok), logger=lg
            )
        for s in snaps:
            write_provenance(s, role="synthesizer", d_pretrain_hash=h, init=base_dir)
        return {
            "final_dir": res.final_dir,
            "snapshots": [str(s) for s in snaps],
            "pairs": len(pairs),
            "final_loss": res.final_loss,
            "steps": res.steps,
        }

    def _generator(model_dir: str, tok: Any, h: str) -> Generator:
        require_provenance(model_dir, roles=("synthesizer",), d_pretrain_hash=h)  # D-SBP-16
        gen_cfg = cfg.synthesize.generate
        if gen_cfg.backend == "vllm":
            from csia.core.infer.vllm_backend import VLLMGenerator

            return VLLMGenerator(model_dir, seed=seed)
        return HFGenerator(load_model(model_dir), tok, batch_size=gen_cfg.batch_size)

    def mideval(ctx: StageContext) -> dict[str, Any]:
        if "sbp" not in pt.arms:
            return {"skipped": True}
        h = ctx.output("split", "d_pretrain_hash")
        tok = tok_of(ctx)
        docs = PackedDataset(ctx.outputs["pack"]["d_pretrain"]["bin"])
        d_texts = [r["text"] for r in read_sharded_jsonl(ctx.output("split", "dirs")["d_pretrain"])]
        return run_mideval(
            cfg,
            snapshots=ctx.output("synth_tune", "snapshots"),
            generator_for=lambda d: _generator(d, tok, h),
            docs=docs,
            d_texts=d_texts,
            sep_id=sep_id(tok),
            out_dir=ctx.stage_dir,
            pairs_path=ctx.output("pairing", "pairs_path"),
            yes=yes,
        )

    def synthesize_stage(ctx: StageContext) -> dict[str, Any]:
        if "sbp" not in pt.arms:
            return {"skipped": True}
        if not ctx.output("mideval", "passed"):
            raise RuntimeError(
                "mideval failed: synthesis is blocked (Ap. B.2.3). Reasons: "
                + "; ".join(ctx.output("mideval", "reasons"))
            )
        tok = tok_of(ctx)
        gen = _generator(ctx.output("synth_tune", "final_dir"), tok, ctx.output("split", "d_pretrain_hash"))
        docs = PackedDataset(ctx.outputs["pack"]["d_pretrain"]["bin"])
        wanted = max([pt.synth_tokens, *pt.sweep_synth_tokens])
        margin = cfg.synthesize.extra_tokens if cfg.synthesize.extra_tokens is not None else pt.train.seq_len
        out = ctx.stage_dir / "synthetic"
        stats = synthesize(
            gen,
            docs,
            cfg.synthesize.generate,
            out,
            sep_id=sep_id(tok),
            target_tokens=wanted + margin,
            seed=seed,
        )
        packed = pack_texts(iter_texts(out), tok, ctx.stage_dir / "synthetic_bin")
        return {
            "dir": str(out),
            "bin": str(ctx.stage_dir / "synthetic_bin"),
            "requested_tokens": wanted + margin,
            "packed_tokens": packed.n_tokens,
            **stats.to_dict(),
        }

    def sbp(ctx: StageContext) -> dict[str, Any]:
        if "sbp" not in pt.arms:
            return {"skipped": True}
        syn = ctx.outputs["synthesize"]
        real = ctx.outputs["pack"]["d_pretrain"]["bin"]
        available = (syn["packed_tokens"] // pt.train.seq_len) * pt.train.seq_len
        out: dict[str, Any] = {"arms": {}, "short_synthetic": []}
        for tokens in dict.fromkeys([pt.synth_tokens, *pt.sweep_synth_tokens]):
            use = tokens
            if tokens > available:
                if not pt.allow_short_synthetic:
                    raise ValueError(
                        f"synthesis produced {available} usable tokens but ‖S_pretrain‖ = {tokens}; synthetic "
                        "documents are never repeated (§3.4.2). Raise generation limits or set "
                        "pretrain.allow_short_synthetic (smoke only)."
                    )
                use = available
                out["short_synthetic"].append({"requested": tokens, "used": use})
            name = "sbp" if tokens == pt.synth_tokens else synth_arm_name(tokens)
            out["arms"][name] = _pretrain(ctx, name, real, use, syn["bin"] if use else None)
        return out

    # ------------------------------------------------------------------ evaluation and analysis
    def models_of(ctx: StageContext) -> dict[str, dict[str, Any]]:
        arms: dict[str, dict[str, Any]] = {"baseline": ctx.outputs["baseline"]}
        if not ctx.outputs["oracle"].get("skipped"):
            arms["oracle"] = ctx.outputs["oracle"]
        if not ctx.outputs["sbp"].get("skipped"):
            arms.update(ctx.outputs["sbp"]["arms"])
        return arms

    def evaluate(ctx: StageContext) -> dict[str, Any]:
        tok = tok_of(ctx)
        heldout = ctx.output("split", "dirs").get("heldout")
        return evaluate_models(cfg, models_of(ctx), tok, heldout_dir=heldout, out_dir=ctx.stage_dir)

    def analysis(ctx: StageContext) -> dict[str, Any]:
        if "sbp" not in pt.arms:
            return {"skipped": True}
        return run_analysis(
            cfg,
            synthetic_dir=ctx.output("synthesize", "dir"),
            d_pretrain_dir=ctx.output("split", "dirs")["d_pretrain"],
            out_dir=ctx.stage_dir,
            yes=yes,
        )

    def report(ctx: StageContext) -> dict[str, Any]:
        from csia.sbp.eval.config import build_report

        refs = load_references(REFERENCES)
        text = build_report(cfg, ctx.outputs, refs)
        out_dir = run_dir / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.md").write_text(text, encoding="utf-8")
        keep = ("pool", "split", "pack", "pairing", "synth_tune", "mideval", "synthesize", "eval", "analysis")
        summary = {k: ctx.outputs.get(k) for k in keep}
        summary["arms"] = {k: v.get("mixture") for k, v in models_of(ctx).items()}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return {"report": str(out_dir / "report.md")}

    # ------------------------------------------------------------------ appendix analyses (pair-analysis)
    def pair_bins(ctx: StageContext) -> dict[str, Any]:
        """Fig. B.2(b, c): Pair-copying and Pair-irrelevance of the per-bin candidate samples."""
        if "sbp" not in pt.arms:
            return {"skipped": True}
        from csia.sbp.analysis.appendix import run_pair_bins

        samples = ctx.output("pairing", "samples_path")
        if samples is None:
            return {"skipped": True, "reason": "the pairing stage wrote no per-bin samples"}
        return run_pair_bins(cfg, samples_path=samples, out_dir=ctx.stage_dir, yes=yes)

    def random_pairs(ctx: StageContext) -> dict[str, Any]:
        """Table B.1 (App. B.1.3): synthesizer trained on random pairs, then embedding similarities."""
        if "sbp" not in pt.arms:
            return {"skipped": True}
        from csia.core.embed import build_embedder
        from csia.sbp.analysis.appendix import SIMILARITY_JSON, random_index_pairs, similarity_sets
        from csia.sbp.analysis.random_pairs import embedding_similarity_table, similarity_report

        pairs = load_pairs(ctx.output("pairing", "pairs_path"), max_pairs=cfg.synth_tune.max_pairs)
        if not len(pairs):
            return {"skipped": True, "reason": "D_ST is empty"}
        tok = tok_of(ctx)
        h = ctx.output("split", "d_pretrain_hash")
        base_dir = ctx.output("baseline", "final_dir")
        require_provenance(base_dir, roles=("baseline",), d_pretrain_hash=h)  # same init as SBP (D-SBP-16)
        docs = PackedDataset(ctx.outputs["pack"]["d_pretrain"]["bin"])
        rnd = random_index_pairs(pairs, docs.n_docs, seed=seed)
        train = cfg.synth_tune.train.model_copy(update={"snapshot_every": None})  # same recipe as SBP
        model = load_model(base_dir, min_positions=train.seq_len)
        with MetricsLogger(ctx.stage_dir / "synth_tune" / "metrics.jsonl", console=False) as lg:
            res, _ = run_synth_tune(
                model, tok, docs, rnd, train, ctx.stage_dir / "synth_tune", sep_id=sep_id(tok), logger=lg
            )
        if res.final_dir is None:
            raise RuntimeError("the random-pairs synthesizer-tuning produced no final model")
        write_provenance(res.final_dir, role="synthesizer", d_pretrain_hash=h, init=base_dir, pairs="random")
        n = cfg.analysis.quality.pair_samples
        gen_dir = ctx.stage_dir / "generated_random"
        gen_stats = synthesize(
            _generator(res.final_dir, tok, h),
            docs,
            cfg.synthesize.generate,
            gen_dir,
            sep_id=sep_id(tok),
            target_docs=n if n is not None else len(rnd),
            seed=seed + 2,
        )
        d_texts = [r["text"] for r in read_sharded_jsonl(ctx.output("split", "dirs")["d_pretrain"])]
        sets = similarity_sets(
            d_texts,
            pairs,
            list(read_sharded_jsonl(ctx.output("synthesize", "dir"))),
            list(read_sharded_jsonl(gen_dir)),
            samples=n,
            seed=seed,
        )
        embedder = build_embedder(cfg.pairing.embedder)
        table = embedding_similarity_table(
            embedder,
            paired=sets["paired"],
            random=sets["random"],
            generated_sbp=sets["generated_sbp"],
            generated_random=sets["generated_random"],
        )
        sim = {k: v.to_dict() for k, v in table.items()}
        (ctx.stage_dir / SIMILARITY_JSON).write_text(json.dumps(sim, indent=2), encoding="utf-8")
        rep = similarity_report(table, load_references(REFERENCES))
        rep.notes.append(f"Embedder: {embedder.name}; up to {n} pairs per column.")
        (ctx.stage_dir / "similarity_report.md").write_text(rep.to_markdown(), encoding="utf-8")
        return {
            "similarity": sim,
            "embedder": embedder.name,
            "random_synth": {
                "final_dir": res.final_dir,
                "pairs": len(rnd),
                "final_loss": res.final_loss,
                "steps": res.steps,
            },
            "generated_random": gen_stats.to_dict(),
        }

    c = cfg.model_dump(mode="json")
    p = c["pretrain"]
    stages = [
        Stage("pool", pool, c["data"]["corpus"]),
        Stage("tokenizer", tokenizer, {"t": c["tokenizer"], "n": c["data"]["tokenizer_train_docs"]}),
        Stage("split", split, c["data"]["split"]),
        Stage("pack", pack, None),
        Stage("baseline", baseline, {"arch": c["arch"], "train": p["train"], "budget": p["budget_tokens"]}),
        Stage(
            "oracle",
            oracle,
            {"arch": c["arch"], "train": p["train"], "budget": p["budget_tokens"], "on": "oracle" in pt.arms},
        ),
        Stage("pairing", pairing, {"pairing": c["pairing"], "on": "sbp" in pt.arms}),
        Stage("synth_tune", synth_tune, c["synth_tune"]),
        Stage("mideval", mideval, {"m": c["analysis"]["mideval"], "j": c["judge"], "g": c["synthesize"]}),
        Stage(
            "synthesize",
            synthesize_stage,
            {"s": c["synthesize"], "t": [p["synth_tokens"], p["sweep_synth_tokens"]]},
        ),
        Stage("sbp", sbp, {"arch": c["arch"], "p": p}),
        Stage("eval", evaluate, c["eval"]),
        Stage("analysis", analysis, {"a": c["analysis"], "j": c["judge"]}),
        Stage("report", report, {"scale": c["run"]["scale"]}),
    ]
    if appendix:
        q = c["analysis"]["quality"]
        stages += [
            Stage(
                "pair_bins",
                pair_bins,
                {"a": c["pairing"]["analysis"], "q": q, "j": c["judge"]},
                description="Fig. B.2(b, c): judge the per-bin pair samples",
            ),
            Stage(
                "random_pairs",
                random_pairs,
                {
                    "s": c["synth_tune"],
                    "g": c["synthesize"]["generate"],
                    "e": c["pairing"]["embedder"],
                    "n": q["pair_samples"],
                },
                description="Table B.1: random-pairs synthesizer and embedding similarities",
            ),
        ]
    return Pipeline(run_dir, stages)
