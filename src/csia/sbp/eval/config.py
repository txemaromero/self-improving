"""Pipeline glue for the SBP evaluation (§3.4.1) and the Table 3.2 report.

Every arm is evaluated "with either zero-shot or few-shot prompts" on the raw pretrained model (no
instruction tuning, §3.4.1):

* perplexity: a held-out split of the pool (always; the stand-in for OpenWebText2 in ``smoke``), plus
  OpenWebText2 / LAMBADA / five-shot MMLU from local files when given (huggingface.co is unreachable here,
  DECISIONS D-ENV-2). Per-token perplexity is the headline, with the normalisation recorded (D-SBP-7);
* QA accuracy: lm-evaluation-harness (ARC-C/E, SciQ, Winogrande 0-shot; TriviaQA, WebQS 1-shot) or, in
  ``smoke``, the built-in log-likelihood multiple-choice evaluator on synthetic items;
* loss-vs-compute curves (Fig. 3.3) from the pretraining snapshots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import read_sharded_jsonl
from csia.core.eval import Measured, ReferenceValue, Report
from csia.sbp.eval.mmlu_ppl import MMLUPplConfig
from csia.sbp.eval.perplexity import PerplexityConfig
from csia.sbp.eval.qa_harness import QAHarnessConfig

if TYPE_CHECKING:
    from csia.sbp.config import SBPRunConfig


class EvalSection(StrictModel):
    perplexity: PerplexityConfig = Field(default_factory=PerplexityConfig)
    heldout_max_docs: int | None = Field(default=None, gt=0)
    owt2_path: str | None = None  # local OpenWebText2 documents (§3.4.1)
    lambada_path: str | None = None  # local LAMBADA (lm-eval ``lambada_openai`` format)
    lambada_mode: Literal["target_word", "full_text", "both"] = "target_word"
    mmlu_test_path: str | None = None  # local cais/mmlu test split
    mmlu_dev_path: str | None = None  # local cais/mmlu dev split (the 5 shots)
    mmlu: MMLUPplConfig = Field(default_factory=MMLUPplConfig)
    max_docs: int | None = Field(default=None, gt=0)  # cap on OWT2 / LAMBADA / MMLU items
    synthetic_mmlu: int = Field(default=0, ge=0)  # smoke: synthetic MMLU-style items
    qa: Literal["harness", "builtin", "none"] = "harness"
    harness: QAHarnessConfig = Field(default_factory=QAHarnessConfig)
    builtin_items: int = Field(default=24, gt=0)  # smoke: synthetic multiple-choice items
    curves: bool = True  # Fig. 3.3: held-out loss of each pretraining snapshot
    dtype: Literal["float32", "bfloat16"] = "float32"
    report_scale: Literal["200b", "1t_3b", "1t_6b"] = "200b"  # Table 3.2 / 3.3 column used as reference


def _heldout(directory: str | None, limit: int | None) -> list[str]:
    if directory is None:
        return []
    texts = [r["text"] for r in read_sharded_jsonl(directory)]
    return texts[:limit] if limit else texts


def evaluate_model(cfg: SBPRunConfig, model_dir: str, tok: Any, heldout: list[str]) -> dict[str, Any]:
    from csia.sbp.eval.perplexity import (
        evaluate_lambada,
        evaluate_perplexity,
        load_lambada,
        load_openwebtext2,
    )
    from csia.sbp.pipeline import load_model

    e = cfg.eval
    model = load_model(model_dir, dtype=e.dtype)
    model.eval()
    out: dict[str, Any] = {}
    if heldout:
        out["heldout"] = evaluate_perplexity(model, tok, heldout, e.perplexity).to_dict()
    if e.owt2_path:
        texts = load_openwebtext2(e.owt2_path, max_docs=e.max_docs, seed=cfg.run.seed)
        out["openwebtext2"] = evaluate_perplexity(model, tok, texts, e.perplexity).to_dict()
    if e.lambada_path:
        texts = load_lambada(e.lambada_path, max_docs=e.max_docs, seed=cfg.run.seed)
        out["lambada"] = evaluate_lambada(model, tok, texts, e.perplexity, mode=e.lambada_mode).to_dict()
    mmlu = _mmlu(cfg)
    if mmlu is not None:
        from csia.sbp.eval.mmlu_ppl import evaluate_mmlu_ppl

        test, dev = mmlu
        key = "mmlu_5shot" if e.mmlu_test_path else "mmlu_5shot_synthetic"  # synthetic items: no reference
        out[key] = evaluate_mmlu_ppl(model, tok, test, dev, e.mmlu).to_dict()
    if e.qa == "builtin":
        from csia.sbp.eval.qa_harness import evaluate_multiple_choice, synthetic_mc_items

        items = synthetic_mc_items(e.builtin_items, cfg.run.seed)
        out["qa"] = {"synthetic_mc": evaluate_multiple_choice(model, tok, items).to_dict()}
    elif e.qa == "harness":
        from csia.sbp.eval.qa_harness import run_lm_eval

        out["qa"] = run_lm_eval(model_dir, e.harness)
    return out


def _mmlu(cfg: SBPRunConfig) -> tuple[list[Any], list[Any]] | None:
    from csia.sbp.eval.mmlu_ppl import load_mmlu, synthetic_mmlu_items

    e = cfg.eval
    if e.mmlu_test_path and e.mmlu_dev_path:
        test = load_mmlu(e.mmlu_test_path, split="test")
        dev = load_mmlu(e.mmlu_dev_path, split="dev")
        return (test[: e.max_docs] if e.max_docs else test), dev
    if e.synthetic_mmlu:
        items = synthetic_mmlu_items(e.synthetic_mmlu + 5 * 2, cfg.run.seed)
        return items[: e.synthetic_mmlu], items[e.synthetic_mmlu :]
    return None


def heldout_curve(
    cfg: SBPRunConfig,
    snapshots: list[str],
    final: dict[str, Any],
    tok: Any,
    heldout: list[str],
    *,
    key: str = "heldout",
) -> list[dict[str, Any]]:
    """Fig. 3.3: held-out loss (nats per token) against tokens seen, one point per snapshot. ``key`` names
    the evaluation set in ``final["metrics"]`` (the final model's point): ``heldout`` or ``openwebtext2``."""
    from csia.sbp.eval.perplexity import evaluate_perplexity
    from csia.sbp.pipeline import load_model

    points = []
    for snap in snapshots:
        meta = json.loads((Path(snap) / "snapshot.json").read_text(encoding="utf-8"))
        model = load_model(snap, dtype=cfg.eval.dtype)
        model.eval()
        r = evaluate_perplexity(model, tok, heldout, cfg.eval.perplexity)
        points.append({"tokens_seen": meta["tokens_seen"], "loss": r.nll_per_token})
    if key in final.get("metrics", {}):
        points.append({"tokens_seen": final["tokens_seen"], "loss": final["metrics"][key]["nll_per_token"]})
    return points


def evaluate_models(
    cfg: SBPRunConfig, arms: dict[str, dict[str, Any]], tok: Any, *, heldout_dir: str | None, out_dir: Path
) -> dict[str, Any]:
    heldout = _heldout(heldout_dir, cfg.eval.heldout_max_docs)
    owt2: list[str] = []
    if cfg.eval.curves and cfg.eval.owt2_path:  # Fig. 3.3 plots the OpenWebText2 test loss (L2433-2450)
        from csia.sbp.eval.perplexity import load_openwebtext2

        owt2 = load_openwebtext2(cfg.eval.owt2_path, max_docs=cfg.eval.max_docs, seed=cfg.run.seed)
    results: dict[str, Any] = {}
    for arm, info in arms.items():
        metrics = evaluate_model(cfg, info["final_dir"], tok, heldout)
        results[arm] = {"metrics": metrics, "tokens_seen": info["tokens_seen"]}
        if cfg.eval.curves and heldout and info.get("snapshots"):
            results[arm]["curve"] = heldout_curve(cfg, info["snapshots"], results[arm], tok, heldout)
        if owt2 and info.get("snapshots"):
            results[arm]["curve_openwebtext2"] = heldout_curve(
                cfg, info["snapshots"], results[arm], tok, owt2, key="openwebtext2"
            )
    (out_dir / "eval.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return {"results": results}


# --------------------------------------------------------------------------- report
def arm_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Flatten one arm's evaluation into the metric keys of :mod:`csia.sbp.eval.report`."""
    out: dict[str, float] = {}
    for key in ("heldout", "openwebtext2", "mmlu_5shot", "mmlu_5shot_synthetic"):
        if key in metrics:
            out[key] = float(metrics[key]["token_perplexity"])
    if "lambada" in metrics:
        out["lambada"] = float(metrics["lambada"]["perplexity"])
    for k, v in (metrics.get("qa") or {}).items():
        out[k] = float(v["acc"]) if isinstance(v, dict) else float(v)
    return out


def _n(x: Any) -> str:
    return f"{int(x):,}" if isinstance(x, int | float) else str(x)


def _data_notes(cfg: SBPRunConfig, outputs: dict[str, Any]) -> str:
    rep = Report("Cómputo igualado, datos y síntesis")  # notes only
    arms: dict[str, Any] = {}
    for name in ("baseline", "oracle"):
        if outputs.get(name) and not outputs[name].get("skipped"):
            arms[name] = outputs[name]
    arms.update(outputs.get("sbp", {}).get("arms", {}))
    for name, info in arms.items():
        mix = info.get("mixture") or {}
        if not mix:
            continue
        rep.notes.append(
            f"{name}: {_n(mix['steps'])} pasos × {_n(mix['tokens_per_step'])} = {_n(mix['total_tokens'])} tokens; "
            f"sintético {100 * mix['synthetic_fraction']:.1f} % ({_n(mix['synthetic_examples'])} bloques, "
            f"{100 * mix['synthetic_pool_used']:.1f} % del pool sintético, ninguno repetido); reales repetidos "
            f"{mix['real_repetitions']:.2f}× (memoria a escala 200B: base 20×, SBP 12,5×; §3.4.2)."
        )
    split = outputs.get("split") or {}
    if split:
        tok = split.get("tokens", {})
        rep.notes.append(
            f"Pool: {_n(split.get('pool_docs', 0))} documentos, {_n(split.get('too_long', 0))} con más de "
            f"{_n(cfg.data.split.max_doc_tokens)} tokens descartados (§3.4.1). Tokens de D_pretrain / oráculo / "
            f"heldout: {_n(tok.get('d_pretrain', 0))} / {_n(tok.get('oracle', 0))} / {_n(tok.get('heldout', 0))}."
        )
    pairing = outputs.get("pairing") or {}
    if pairing and not pairing.get("skipped"):
        rep.notes.append(
            f"Emparejado (Ap. B.1.1): {_n(pairing.get('n_candidates', 0))} candidatos top-k → "
            f"{_n(pairing.get('n_above_alpha', 0))} con sim > α = {pairing.get('alpha')} → "
            f"{_n(pairing.get('n_removed_near_duplicates', 0))} casi-duplicados eliminados → "
            f"{_n(pairing.get('n_pairs', 0))} pares en D_ST."
        )
    mid = outputs.get("mideval") or {}
    if mid and not mid.get("skipped"):
        verdict = "superado" if mid["passed"] else "NO superado (" + "; ".join(mid["reasons"]) + ")"
        nov = ", ".join(
            f"{k}: {'—' if v is None else f'{v:.2f}'}" for k, v in mid["pair_novelty_by_snapshot"].items()
        )
        rep.notes.append(
            f"Mideval (Ap. B.2.3) {verdict}. Pair-novelty por checkpoint del sintetizador: {nov}."
        )
    syn = outputs.get("synthesize") or {}
    if syn and not syn.get("skipped"):
        rep.notes.append(
            f"Síntesis: {_n(syn['attempted'])} documentos generados, {_n(syn['rejected_repetition'])} eliminados "
            f"por shingles de 13 tokens repetidos ({100 * syn['repetition_rate']:.1f} %), {_n(syn['kept'])} "
            f"conservados ({_n(syn['tokens'])} tokens; pedidos {_n(syn['requested_tokens'])})."
        )
    for short in (outputs.get("sbp") or {}).get("short_synthetic", []):
        rep.notes.append(
            f"AVISO: la síntesis no alcanzó ‖S_pretrain‖ = {_n(short['requested'])} tokens y el brazo usó "
            f"{_n(short['used'])} (pretrain.allow_short_synthetic, solo smoke). El cómputo total no cambia."
        )
    return f"## {rep.title}\n\n" + "\n".join(f"- {n}" for n in rep.notes) + "\n"


def build_report(cfg: SBPRunConfig, outputs: dict[str, Any], refs: dict[str, ReferenceValue]) -> str:
    """Markdown report: Table 3.2 comparison, extra arms and Fig. 3.3 points, compute matching and the data
    funnel, and (from the analysis stage) Table 3.3. Measured and reference values stay in separate columns."""
    from csia.sbp.eval.report import PERPLEXITY_METRICS, QA_METRICS, compare_runs, reference_report

    results = outputs.get("eval", {}).get("results", {})
    flat = {arm: arm_metrics(r["metrics"]) for arm, r in results.items()}
    harness = cfg.eval.qa == "harness"
    table = compare_runs(
        flat.get("baseline", {}),
        flat.get("sbp", {}),
        flat.get("oracle", {}),
        perplexity_metrics=("heldout", "mmlu_5shot_synthetic", *PERPLEXITY_METRICS),
        qa_metrics=QA_METRICS if harness else (),
    )
    title = f"SBP — {cfg.run.name} (escala {cfg.run.scale.value}): línea base, Δ SBP y Δ oráculo (Tabla 3.2)"
    main = reference_report(table, refs, cfg.eval.report_scale, title=title)
    main.notes.append(
        "`heldout`: documentos del pool fuera de D_pretrain y del oráculo (D-SBP-14); sin referencia."
    )
    if cfg.run.scale.value != "paper":
        main.notes.append(
            "Escala distinta de `paper`: las referencias son de los modelos de 3B/6B de la memoria y no son "
            "comparables; la memoria advierte que SBP «cannot be scaled down» (§3.7.1)."
        )
    sections = [main.to_markdown(), table.to_markdown()]

    extra = Report("Brazos adicionales, QA sintética y curvas (solo medido)")
    for arm, m in flat.items():
        if arm.startswith("sbp-") and "heldout" in m:
            extra.add(f"{arm}: perplejidad heldout (barrido, Ap. B.1.2)", Measured(m["heldout"]))
        if not harness and "synthetic_mc" in m:
            extra.add(f"{arm}: exactitud MC sintética (smoke)", Measured(m["synthetic_mc"], "%"))
    for arm, r in results.items():
        for point in r.get("curve", []):
            extra.add(
                f"{arm}: pérdida heldout (nats/token) con {_n(point['tokens_seen'])} tokens vistos (Fig. 3.3)",
                Measured(float(point["loss"])),
            )
    if extra.rows:
        sections.append(extra.to_markdown())
    sections.append(_data_notes(cfg, outputs))
    quality = (outputs.get("analysis") or {}).get("report_md")
    if quality:
        sections.append(Path(quality).read_text(encoding="utf-8"))
    return "\n".join(sections)
