"""SBP evaluation (§3.4.1, Table 3.2): perplexity with a sliding window, LAMBADA, five-shot MMLU perplexity,
the lm-eval wrapper and built-in multiple-choice evaluator, the Table 3.2 comparison and references.yaml."""

from __future__ import annotations

import gzip
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from csia.core.eval import load_references
from csia.core.models import ModelConfig, build_causal_lm
from csia.sbp.eval.mmlu_ppl import (
    MMLUItem,
    MMLUPplConfig,
    build_mmlu_ppl_text,
    evaluate_mmlu_ppl,
    format_example,
    load_mmlu,
    mmlu_ppl_texts,
    synthetic_mmlu_items,
)
from csia.sbp.eval.perplexity import (
    PerplexityConfig,
    continuation_logprobs,
    encode_pair,
    evaluate_lambada,
    evaluate_perplexity,
    lambada_split,
    load_text_documents,
    plan_windows,
    synthetic_texts,
)
from csia.sbp.eval.qa_harness import (
    QA_TASKS,
    LmEvalNotInstalled,
    MCItem,
    QAHarnessConfig,
    evaluate_multiple_choice,
    extract_accuracies,
    run_lm_eval,
    synthetic_mc_items,
)
from csia.sbp.eval.report import (
    AVERAGE_QA,
    PERPLEXITY_METRICS,
    QA_METRICS,
    average_qa,
    captured_percent,
    compare_runs,
    reference_report,
)

REFERENCES = Path(__file__).resolve().parents[3] / "src" / "csia" / "sbp" / "references.yaml"


@pytest.fixture(scope="module")
def tiny_lm(tiny_tokenizer: Any) -> Any:
    cfg = ModelConfig(
        arch="gpt2", vocab_size=len(tiny_tokenizer), d_model=32, n_layers=2, n_heads=2, max_seq_len=128
    )
    return build_causal_lm(
        cfg, bos_token_id=tiny_tokenizer.bos_token_id, eos_token_id=tiny_tokenizer.eos_token_id
    )


def ids_of(tok: Any, text: str) -> list[int]:
    return [tok.bos_token_id, *tok(text, add_special_tokens=False)["input_ids"]]


@torch.no_grad()
def manual_nll(model: Any, ids: list[int], targets: range | None = None, start: int = 0) -> tuple[float, int]:
    """Summed NLL of ``ids[t]`` for t in ``targets`` given ``ids[start:t]`` (one forward over ids[start:end])."""
    targets = targets or range(1, len(ids))
    end = max(targets) + 1
    logits = model(torch.tensor([ids[start:end]])).logits[0].float()
    logp = torch.log_softmax(logits, -1)
    total = -sum(float(logp[t - 1 - start, ids[t]]) for t in targets)
    return total, len(targets)


# --------------------------------------------------------------------------- perplexity
def test_perplexity_equals_exp_of_mean_token_nll(tiny_lm: Any, tiny_tokenizer: Any) -> None:
    texts = synthetic_texts(5, seed=3)
    res = evaluate_perplexity(tiny_lm, tiny_tokenizer, texts, PerplexityConfig(batch_size=2))
    total, count = 0.0, 0
    for t in texts:
        nll, n = manual_nll(tiny_lm, ids_of(tiny_tokenizer, t))
        total, count = total + nll, count + n
    assert res.n_tokens == count == sum(len(ids_of(tiny_tokenizer, t)) - 1 for t in texts)
    assert res.token_perplexity == pytest.approx(math.exp(total / count), rel=1e-5)
    assert res.nll_per_token == pytest.approx(total / count, rel=1e-5)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    assert res.bits_per_byte == pytest.approx(total / math.log(2) / n_bytes, rel=1e-5)
    assert res.word_perplexity == pytest.approx(
        math.exp(total / sum(len(t.split()) for t in texts)), rel=1e-5
    )
    assert res.normalisation["add_bos"] is True and res.normalisation["max_length"] == 128
    assert res.doc_mean_token_perplexity == pytest.approx(sum(d.perplexity for d in res.per_doc) / len(texts))


def test_perplexity_is_batch_invariant_and_without_bos(tiny_lm: Any, tiny_tokenizer: Any) -> None:
    texts = synthetic_texts(6, seed=5, sentences_per_doc=3)
    one = evaluate_perplexity(tiny_lm, tiny_tokenizer, texts, PerplexityConfig(batch_size=1))
    many = evaluate_perplexity(tiny_lm, tiny_tokenizer, texts, PerplexityConfig(batch_size=6))
    assert many.token_perplexity == pytest.approx(one.token_perplexity, rel=1e-5)
    no_bos = evaluate_perplexity(tiny_lm, tiny_tokenizer, texts, PerplexityConfig(add_bos=False))
    assert no_bos.n_tokens == one.n_tokens - len(texts)


@pytest.mark.parametrize(
    ("n", "w", "stride"), [(1, 8, 4), (2, 8, 4), (8, 8, 4), (9, 8, 7), (40, 16, 8), (37, 10, 3)]
)
def test_plan_windows_scores_every_target_once(n: int, w: int, stride: int) -> None:
    windows = plan_windows(n, w, stride)
    scored = [t for s, e, first in windows for t in range(first, e)]
    assert scored == list(range(1, n))
    for s, e, first in windows:
        assert e - s <= w and s <= first - 1
    with pytest.raises(ValueError):
        plan_windows(n, w, w)


def test_sliding_window_matches_manual_windows(tiny_lm: Any, tiny_tokenizer: Any) -> None:
    text = synthetic_texts(1, seed=11)[0]
    ids = ids_of(tiny_tokenizer, text)
    assert 40 < len(ids) <= 128  # longer than the sliding window, within the model's context
    w, stride = 16, 8
    windows = plan_windows(len(ids), w, stride)
    assert windows[:3] == [(0, 16, 1), (8, 24, 16), (16, 32, 24)]
    assert windows[-1][1] == len(ids)
    manual = sum(manual_nll(tiny_lm, ids, range(first, e), start=s)[0] for s, e, first in windows)
    res = evaluate_perplexity(tiny_lm, tiny_tokenizer, [text], PerplexityConfig(max_length=w, stride=stride))
    assert res.n_tokens == len(ids) - 1
    assert res.per_doc[0].nll == pytest.approx(manual, rel=1e-5)
    # A window at least as long as the document reproduces the single full-context pass.
    full = evaluate_perplexity(tiny_lm, tiny_tokenizer, [text], PerplexityConfig(max_length=len(ids)))
    assert full.per_doc[0].nll == pytest.approx(manual_nll(tiny_lm, ids)[0], rel=1e-5)
    assert full.n_tokens == res.n_tokens


def test_continuations_and_lambada(tiny_lm: Any, tiny_tokenizer: Any) -> None:
    assert (
        encode_pair(tiny_tokenizer, "the cat ", "sees")[1]
        == encode_pair(tiny_tokenizer, "the cat", " sees")[1]
    )
    assert lambada_split("he opened the door") == ("he opened the", " door")
    texts = synthetic_texts(4, seed=2, sentences_per_doc=2)
    scores = continuation_logprobs(tiny_lm, tiny_tokenizer, [lambada_split(t) for t in texts], batch_size=3)
    for t, s in zip(texts, scores, strict=True):
        ctx, cont = lambada_split(t)
        c_ids, k_ids = encode_pair(tiny_tokenizer, ctx, cont)
        ids = [tiny_tokenizer.bos_token_id, *c_ids, *k_ids]
        nll, n = manual_nll(tiny_lm, ids, range(len(ids) - len(k_ids), len(ids)))
        assert s.logprob == pytest.approx(-nll, rel=1e-5) and s.n_tokens == n
    res = evaluate_lambada(tiny_lm, tiny_tokenizer, texts)
    assert res.perplexity == pytest.approx(math.exp(-sum(s.logprob for s in scores) / len(scores)), rel=1e-5)
    assert 0.0 <= res.accuracy <= 1.0 and res.mode == "target_word"
    both = evaluate_lambada(tiny_lm, tiny_tokenizer, texts, mode="both")
    assert both.full_text is not None and both.perplexity == pytest.approx(res.perplexity)


# --------------------------------------------------------------------------- five-shot MMLU perplexity
def _item(q: str, answer: int, subject: str = "high_school_geography") -> MMLUItem:
    return MMLUItem(subject, q, ("Paris", "Rome", "Lima", "Oslo"), answer)


def test_mmlu_ppl_text_is_five_shots_plus_question_plus_correct_answer() -> None:
    shots = [_item(f"Shot {i}?", i % 4) for i in range(6)]
    test = _item("What is the capital of Peru?", 2)
    text = build_mmlu_ppl_text(test, shots, MMLUPplConfig())
    blocks = text.split("\n\n")
    assert (
        blocks[0] == "The following are multiple choice questions (with answers) about high school geography."
    )
    assert len(blocks) == 1 + 5 + 1  # header + 5 shots + the test question
    assert blocks[1] == "Shot 0?\nA. Paris\nB. Rome\nC. Lima\nD. Oslo\nAnswer: A"
    assert blocks[-1] == "What is the capital of Peru?\nA. Paris\nB. Rome\nC. Lima\nD. Oslo\nAnswer: C"
    assert format_example(test, answer_format="text").endswith("Answer: Lima")
    assert format_example(test, answer_format="letter_and_text").endswith("Answer: C. Lima")
    assert format_example(test, with_answer=False).endswith("D. Oslo\nAnswer:")
    no_header = build_mmlu_ppl_text(test, shots, MMLUPplConfig(include_header=False, k_shot=2))
    assert no_header.count("Answer:") == 3 and not no_header.startswith("The following")


def test_mmlu_ppl_scores_the_whole_text(tiny_lm: Any, tiny_tokenizer: Any) -> None:
    dev = synthetic_mmlu_items(10, seed=0)
    test = synthetic_mmlu_items(4, seed=1)
    assert dev == synthetic_mmlu_items(10, seed=0)
    assert all(it.choices[it.answer] for it in test)
    cfg = MMLUPplConfig(perplexity=PerplexityConfig(max_length=128, stride=64))
    texts = mmlu_ppl_texts(test, dev, cfg)
    assert all(t.count("Answer:") == 6 for t in texts)
    res = evaluate_mmlu_ppl(tiny_lm, tiny_tokenizer, test, dev, cfg)
    direct = evaluate_perplexity(tiny_lm, tiny_tokenizer, texts, cfg.perplexity)
    assert res.token_perplexity == pytest.approx(direct.token_perplexity) and res.normalisation["k_shot"] == 5
    with pytest.raises(ValueError, match="dev examples"):
        mmlu_ppl_texts(test, dev[:3], cfg)


def test_load_mmlu_and_text_documents(tmp_path: Path) -> None:
    rec = {"question": "Q?", "subject": "anatomy", "choices": ["a", "b", "c", "d"], "answer": 1}
    (tmp_path / "mmlu.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps({**rec, "answer": "D"}) + "\n")
    items = load_mmlu(tmp_path / "mmlu.jsonl")
    assert [it.answer for it in items] == [1, 3] and items[0].choices == ("a", "b", "c", "d")
    d = tmp_path / "owt2"
    d.mkdir()
    (d / "a.jsonl").write_text("\n".join(json.dumps({"text": f"doc {i}"}) for i in range(3)) + "\n")
    with gzip.open(d / "b.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": "zipped doc"}) + "\n")
    (d / "c.txt").write_text("passage one\n\npassage two\n")
    (d / "d.json").write_text(json.dumps(["listed doc"]))
    docs = load_text_documents(d)
    assert docs == ["doc 0", "doc 1", "doc 2", "zipped doc", "passage one", "passage two", "listed doc"]
    sample = load_text_documents(d, max_docs=3, seed=1)
    assert len(sample) == 3 and sample == load_text_documents(d, max_docs=3, seed=1)


# --------------------------------------------------------------------------- QA accuracy
def test_builtin_multiple_choice_evaluator(tiny_lm: Any, tiny_tokenizer: Any) -> None:
    items = synthetic_mc_items(6, seed=0)
    reqs = [(it.context, " " + c) for it in items for c in it.choices]
    lls = [s.logprob for s in continuation_logprobs(tiny_lm, tiny_tokenizer, reqs)]
    per_item = [lls[4 * i : 4 * i + 4] for i in range(len(items))]
    best = [max(range(4), key=row.__getitem__) for row in per_item]
    res = evaluate_multiple_choice(tiny_lm, tiny_tokenizer, items, batch_size=5)
    assert list(res.predictions) == best
    assert res.acc == pytest.approx(sum(b == it.gold for b, it in zip(best, items, strict=True)) / len(items))
    rigged = [MCItem(it.context, it.choices, b) for it, b in zip(items, best, strict=True)]
    assert evaluate_multiple_choice(tiny_lm, tiny_tokenizer, rigged).acc == 1.0
    assert res.to_dict()["acc"] == pytest.approx(100 * res.acc)


def test_lm_eval_missing_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "lm_eval", None)
    with pytest.raises(LmEvalNotInstalled, match="eval"):
        run_lm_eval("some/model")


def test_lm_eval_wrapper_groups_tasks_by_shots(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def simple_evaluate(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        res = {}
        for task in kwargs["tasks"]:
            if task in ("triviaqa", "webqs"):
                res[task] = {
                    "exact_match,remove_whitespace": 0.25,
                    "exact_match_stderr,remove_whitespace": 0.01,
                }
            else:
                res[task] = {"acc,none": 0.5, "acc_stderr,none": 0.02, "acc_norm,none": 0.6}
        return {"results": res}

    monkeypatch.setitem(sys.modules, "lm_eval", types.SimpleNamespace(simple_evaluate=simple_evaluate))
    out = run_lm_eval(Path("models/sbp"), QAHarnessConfig(limit=10))
    assert [c["num_fewshot"] for c in calls] == [0, 1]
    assert calls[0]["tasks"] == ["arc_challenge", "arc_easy", "sciq", "winogrande"]
    assert calls[1]["tasks"] == ["triviaqa", "webqs"] and calls[0]["limit"] == 10
    assert calls[0]["model"] == "hf" and calls[0]["model_args"].startswith("pretrained=models/sbp")
    assert out == {
        "arc_challenge": 50.0,
        "arc_easy": 50.0,
        "sciq": 50.0,
        "winogrande": 50.0,
        "triviaqa": 25.0,
        "webqs": 25.0,
    }
    assert QA_TASKS == {
        "arc_challenge": 0,
        "arc_easy": 0,
        "sciq": 0,
        "winogrande": 0,
        "triviaqa": 1,
        "webqs": 1,
    }
    norm = QAHarnessConfig(tasks={"sciq": 0}, metrics={"sciq": "acc_norm"}, as_percent=False)
    assert extract_accuracies({"sciq": {"acc,none": 0.5, "acc_norm,none": 0.6}}, norm) == {"sciq": 0.6}
    with pytest.raises(KeyError):
        extract_accuracies({"sciq": {"f1,none": 0.5}}, norm)


# --------------------------------------------------------------------------- Table 3.2 comparison
def _runs_from_references(scale: str) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    refs = load_references(REFERENCES)
    base, sbp, oracle = {}, {}, {}
    for m in (*PERPLEXITY_METRICS, *QA_METRICS):
        b = refs[f"table3_2/{scale}/{m}/baseline"].value
        base[m] = b
        sbp[m] = b + refs[f"table3_2/{scale}/{m}/sbp_delta"].value
        oracle[m] = b + refs[f"table3_2/{scale}/{m}/oracle_delta"].value
    return base, sbp, oracle


@pytest.mark.parametrize(("scale", "pct"), [("200b", 42), ("1t_3b", 48), ("1t_6b", 58)])
def test_table_3_2_arithmetic_reproduces_the_thesis(scale: str, pct: int) -> None:
    refs = load_references(REFERENCES)
    table = compare_runs(*_runs_from_references(scale))
    avg = table.row(AVERAGE_QA)
    assert avg.baseline == pytest.approx(refs[f"table3_2/{scale}/average_qa/baseline"].value, abs=0.006)
    assert avg.delta_sbp == pytest.approx(refs[f"table3_2/{scale}/average_qa/sbp_delta"].value, abs=0.006)
    assert avg.delta_oracle == pytest.approx(
        refs[f"table3_2/{scale}/average_qa/oracle_delta"].value, abs=0.006
    )
    assert avg.captured_pct is not None and abs(avg.captured_pct - pct) < 1.0  # 0.84/1.73 = 48.6% -> "48%"
    assert refs[f"captured/{scale}"].value == pct
    ppl = table.row("openwebtext2")
    assert ppl.lower_is_better and ppl.delta_sbp == pytest.approx(
        refs[f"table3_2/{scale}/openwebtext2/sbp_delta"].value
    )
    report = reference_report(table, refs, scale).to_markdown()
    assert "Average QA: % of the oracle Δ captured by SBP" in report and "Table 3.2" in report
    assert "| Benchmark | Baseline | Δ SBP | Δ Oracle | % of oracle Δ |" in table.to_markdown()


def test_captured_percent_and_average_edge_cases() -> None:
    assert captured_percent(2.32, 5.54) == pytest.approx(41.877, abs=1e-3)
    assert captured_percent(-0.53, -1.02) == pytest.approx(51.96, abs=0.01)
    assert captured_percent(1.0, 0.0) is None and captured_percent(None, 1.0) is None
    assert average_qa({"arc_easy": 50.0}) is None
    t = compare_runs({"arc_easy": 50.0}, {"arc_easy": 51.0}, {})
    assert t.row("arc_easy").delta_oracle is None and t.row("arc_easy").captured_pct is None
    assert [r.metric for r in t.rows] == ["arc_easy"]
    with pytest.raises(ValueError):
        reference_report(t, {}, "2t")


# --------------------------------------------------------------------------- references.yaml
def test_references_yaml_loads_with_sources() -> None:
    refs = load_references(REFERENCES)
    scales = ("200b", "1t_3b", "1t_6b")
    for scale in scales:
        for m in (*PERPLEXITY_METRICS, *QA_METRICS, AVERAGE_QA):
            for col in ("baseline", "sbp_delta", "oracle_delta"):
                assert f"table3_2/{scale}/{m}/{col}" in refs
    assert refs["table3_3/200b/non_factual"].value == 15.1 and "table3_3/real/pair_copying" not in refs
    assert refs["table_b5/real/error"].value == 1.81 and refs["table_b1/generated_random/mean"].value == 0.32
    assert (
        refs["table_b8/1x400b/webqs"].value == 13.58
        and refs["table_b10/6b_model/average_qa_delta"].value == 2.69
    )
    assert refs["sweep/200b/75b/openwebtext2"].value == pytest.approx(5.21)
    approx = [r for k, r in refs.items() if k.startswith(("fig3_3/", "sweep/")) and "approximate" in r.note]
    assert approx and all("Fig." in r.source for r in approx)
    for key in ("sweep/200b/25b/webqs", "sweep/1t_3b/250b/triviaqa", "sweep/1t_6b/125b/winogrande"):
        assert "approximate" in refs[key].note
    assert all(r.source for r in refs.values())
