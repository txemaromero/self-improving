"""Extractors of Chapter 4 / App. C (csia.reproduce.extract.researcher) on small fixture run directories.

No pipeline runs here: each test writes the files a researcher command would leave in its run directory
(``config.resolved.yaml``, ``search/``, ``best_of_n/``, ``rl/``, ``reports/trajectories.jsonl``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from csia.core.config import dump_yaml, load_config
from csia.core.data import write_jsonl
from csia.reproduce.extract import Context, load_extractors, run_dir_of
from csia.reproduce.extract.researcher import Run
from csia.reproduce.registry import Step, load_registry
from csia.reproduce.render import NotAvailable, Rendered
from csia.researcher.config import ResearcherRunConfig

ROOT = Path(__file__).resolve().parents[3]
IDS = ("fig4_3", "fig4_6", "fig4_7", "tab4_1", "tab4_2", "figC_1")
OPUS = ["ideator.llm.model=claude-opus-4-5", "analysis.reference_model=claude_4_5_opus"]
GPT5 = ["ideator.llm.backend=openai", "ideator.llm.model=gpt-5", "ideator.llm.api_key_env=OPENAI_API_KEY"]
SONNET_GPT5_EXEC = [
    "ideator.llm.model=claude-sonnet-4-5",
    "executor_llm.backend=openai",
    "executor_llm.model=gpt-5",
    "analysis.reference_model=null",
]


def _step(tmp: Path, command: str, config: str, *sets: str) -> Step:
    argv = ["researcher", command, "-c", (ROOT / "configs" / "researcher" / f"{config}.yaml").as_posix()]
    for s in (f"run.storage_root={(tmp / 'artifacts').as_posix()}", *sets):
        argv += ["--set", s]
    return Step(argv=argv)


def _materialize(tmp: Path, step: Step) -> Path:
    """The run directory of ``step`` with its resolved config, as prepare_run_dir writes it."""
    run_dir = run_dir_of(step, cwd=tmp)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(step.config or "", ResearcherRunConfig, step.overrides)
    (run_dir / "config.resolved.yaml").write_text(dump_yaml(cfg), encoding="utf-8")
    return run_dir


def _rec(epoch: int, value: float | None, metric: float | None = None, **extra: Any) -> dict[str, Any]:
    if metric is None:
        metric = value
    return {"epoch": epoch, "idea": f"[Experiment] e{epoch}\n[Code Changes] c", "value": value,
            "metric": metric if value is not None else None, "status": "ok" if value is not None else "run_failed",
            "kind": "initial", **extra}  # fmt: skip


def _render(tmp: Path, rid: str, steps: list[Step], scale: str = "smoke") -> Rendered:
    ctx = Context(spec=load_registry()[rid], scale=scale, steps=steps, work=tmp / "work", cwd=tmp)
    return load_extractors()[rid](ctx)


def _rows(rendered: Rendered) -> dict[str, tuple[float | None, float | None]]:
    return {
        label: (None if m is None else m.value, None if r is None else r.value)
        for table in rendered.tables
        for label, m, r in table.rows
    }


# --------------------------------------------------------------------------- registry
def test_registry_entries_and_shared_run_directories(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    reg = load_registry()
    for rid in IDS:
        assert {"smoke", "dev", "paper"} <= set(reg[rid].scales), rid
        assert rid in load_extractors()
    # every smoke plan except Fig. 4.7's budget pool shares the toy_smoke run directory
    smoke = {
        run_dir_of(st, cwd=ROOT)
        for rid in IDS
        for st in reg[rid].scales["smoke"].steps
        if "best_of_n.budgets=[6,12,18]" not in st.argv
    }
    assert len(smoke) == 1
    # Fig. 4.7 (paper) reuses the nanoGPT GPT-5 search of Fig. 4.6 and the GPT-5 pool of Fig. 4.3
    fig47 = {run_dir_of(st, cwd=ROOT) for st in reg["fig4_7"].scales["paper"].steps}
    fig46 = {run_dir_of(st, cwd=ROOT) for st in reg["fig4_6"].scales["paper"].steps}
    fig43 = {run_dir_of(st, cwd=ROOT) for st in reg["fig4_3"].scales["paper"].steps}
    assert len(fig47) == 1 and fig47 <= fig46 and fig47 <= fig43
    # Tables 4.1 and 4.2 use exactly the six searches of Fig. 4.6; Table 4.1 adds the baselines and the time to
    # 3.28 (D-RES-26), which write into the run directories of the Claude-4.5-Opus searches
    tab41 = reg["tab4_1"].scales["paper"].steps
    searches = [st.argv for st in tab41 if st.argv[1] == "search"]
    assert searches == [st.argv for st in reg["fig4_6"].scales["paper"].steps]
    extra = [st for st in tab41 if st.argv[1] != "search"]
    assert sorted(st.argv[1] for st in extra) == ["baseline", "baseline", "time-to-target", "time-to-target"]
    opus = {
        run_dir_of(st, cwd=ROOT)
        for st in tab41
        if st.argv[1] == "search" and "claude-opus-4-5" in " ".join(st.argv)
    }
    assert {run_dir_of(st, cwd=ROOT) for st in extra} <= opus
    assert {run_dir_of(st, cwd=ROOT) for st in reg["tab4_2"].scales["paper"].steps} == fig46


def test_paper_plans_cover_the_thesis_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)

    def combos(rid: str) -> set[tuple[str, str, str | None]]:
        out = set()
        for st in load_registry()[rid].scales["paper"].steps:
            cfg = load_config(st.config or "", ResearcherRunConfig, st.overrides)
            run = Run(Path("."), cfg.model_dump(mode="json"))
            assert run.label in {
                "Claude-4.5-Opus",
                "Claude-4.5-Sonnet",
                "GPT-5",
                "Gemini 3",
                "Kimi-K2-Thinking",
                "Qwen3-235B-A22B",
            }, run.ideator  # the thesis model ids, not stand-ins
            out.add((run.row, run.env, run.model_key))
        return out

    self_models = {"claude_4_5_opus", "claude_4_5_sonnet", "gpt_5"}
    gpt5_exec = {"claude_4_5_sonnet", "gemini_3", "kimi_k2_thinking", "qwen3_235b_a22b"}
    assert combos("fig4_3") == {
        *(("self", env, m) for env in ("grpo", "nanogpt") for m in self_models),
        *(("executor_gpt5", env, m) for env in ("grpo", "nanogpt") for m in gpt5_exec),
    }
    assert combos("fig4_6") == {("self", env, m) for env in ("grpo", "nanogpt") for m in self_models}


def test_run_labels_name_stand_ins_and_the_mock() -> None:
    def run(model: str, executor: str | None = None) -> Run:
        cfg: dict[str, Any] = {"env": "grpo", "ideator": {"llm": {"model": model}}}
        cfg["executor_llm"] = None if executor is None else {"model": executor}
        return Run(Path("."), cfg)

    assert run("claude-opus-5-5").label == "claude-opus-5-5 (en lugar de Claude-4.5-Opus)"
    assert run("claude-opus-5-5").model_key == "claude_4_5_opus"
    assert run("mock-ideator").label == "MockLLM" and run("mock-ideator").model_key is None
    assert run("Qwen/Qwen3-235B-A22B", "gpt-5").label == "Qwen3-235B-A22B"
    assert run("Qwen/Qwen3-235B-A22B", "gpt-5").row == "executor_gpt5"
    assert run("gpt-5").row == "self" and run("gpt-5", "claude-opus-4-5").row == "executor claude-opus-4-5"


# --------------------------------------------------------------------------- Fig. 4.3
def test_fig4_3_toy_is_kept_apart_from_the_thesis_panels(tmp_path: Path) -> None:
    step = _step(tmp_path, "best-of-n", "toy_smoke")
    run_dir = _materialize(tmp_path, step)
    write_jsonl(
        run_dir / "best_of_n" / "epoch_000.jsonl", [_rec(0, v) for v in (None, 0.3, 0.4, 0.5, None, 0.45)]
    )
    out = _render(tmp_path, "fig4_3", [step])
    toy, *thesis = out.panels
    assert "toy (sin equivalente en la memoria)" in toy.title and "GRPO" not in toy.title
    assert [s.y for s in toy.series] == [[pytest.approx(0.4125)], [0.5]] and not any(
        s.reference for s in toy.series
    )
    assert len(thesis) == 4 and all("solo memoria" in p.title for p in thesis)
    assert all(s.reference for p in thesis for s in p.series)  # no toy number next to a thesis value
    rows = _rows(out)
    toy_row = next(k for k in rows if k.startswith("toy") and "tasa de finalización" in k)
    assert rows[toy_row] == (pytest.approx(200 / 3), None)
    assert rows["GRPO · Autoejecución · Claude-4.5-Sonnet: tasa de finalización (N = 50)"] == (None, 84.0)


def test_fig4_3_paper_runs_share_the_panel_with_their_references(tmp_path: Path) -> None:
    grpo = _step(tmp_path, "best-of-n", "grpo_paper", *OPUS)
    nano = _step(tmp_path, "best-of-n", "nanogpt_paper", *SONNET_GPT5_EXEC, "best_of_n.budgets=[]")
    write_jsonl(_materialize(tmp_path, grpo) / "best_of_n" / "epoch_000.jsonl",
                [_rec(0, 0.5 if k % 2 else None) for k in range(60)])  # fmt: skip
    losses = [3.3, 3.25, None, 3.4]
    write_jsonl(_materialize(tmp_path, nano) / "best_of_n" / "epoch_000.jsonl",
                [_rec(0, None if v is None else 1 / v, v) for v in losses])  # fmt: skip
    out = _render(tmp_path, "fig4_3", [grpo, nano], scale="paper")
    a, b, _, d = out.panels
    assert "solo memoria" not in a.title and "solo memoria" not in d.title and "solo memoria" in b.title
    assert [s.label for s in a.series] == ["media (medido)", "mejor (medido)", "media", "mejor"]
    assert a.series[2].y == [0.44] and a.series[3].y == [0.514]  # Opus self-execution, GRPO (approximate)
    assert d.series[1].y == [3.25] and d.series[3].y == [3.24]  # best loss is the minimum
    rows = _rows(out)
    assert rows["GRPO · Autoejecución · Claude-4.5-Opus: tasa de finalización (N = 50, 25 ejecutadas)"] == (
        50.0,
        80.0,
    )
    assert rows["nanoGPT · Ejecución con GPT-5 · Claude-4.5-Sonnet: mejor"] == (3.25, 3.24)


def test_fig4_3_not_available_without_the_pool(tmp_path: Path) -> None:
    step = _step(tmp_path, "best-of-n", "toy_smoke")
    with pytest.raises(NotAvailable, match="does not exist"):
        _render(tmp_path, "fig4_3", [step])
    _materialize(tmp_path, step)
    with pytest.raises(NotAvailable, match=r"epoch_000\.jsonl not found"):
        _render(tmp_path, "fig4_3", [step])


# --------------------------------------------------------------------------- Fig. 4.6
def test_fig4_6_plots_the_maximum_of_each_epoch(tmp_path: Path) -> None:
    toy = _step(tmp_path, "search", "toy_smoke")
    nano = _step(tmp_path, "search", "nanogpt_paper", *GPT5)
    d = _materialize(tmp_path, toy)
    write_jsonl(d / "search" / "epoch_000.jsonl", [_rec(0, 0.4), _rec(0, 0.6)])
    write_jsonl(d / "search" / "epoch_001.jsonl", [_rec(1, 0.5), _rec(1, None)])  # not monotone
    write_jsonl(d / "search" / "epoch_002.jsonl", [_rec(2, None)])  # every idea failed: no point
    d = _materialize(tmp_path, nano)
    write_jsonl(d / "search" / "epoch_000.jsonl", [_rec(0, 1 / 3.25, 3.25), _rec(0, 1 / 3.2, 3.2)])
    out = _render(tmp_path, "fig4_6", [toy, nano])
    toy_panel, nano_panel, grpo_panel = out.panels
    assert (
        "toy" in toy_panel.title
        and toy_panel.series[0].x == [0.0, 1.0]
        and toy_panel.series[0].y == [0.6, 0.5]
    )
    assert [s.label for s in nano_panel.series] == ["GPT-5", "Claude-4.5-Opus", "Claude-4.5-Sonnet", "GPT-5"]
    assert nano_panel.series[0].y == [pytest.approx(1 / 3.2)] and nano_panel.series[3].y[0] == 0.3087
    assert "solo memoria" in grpo_panel.title and "solo memoria" not in nano_panel.title
    rows = _rows(out)
    assert rows["nanoGPT · GPT-5: mejor pérdida de validación (época 0)"] == (3.2, None)
    assert rows["nanoGPT · Claude-4.5-Opus: mínima pérdida de validación"] == (None, 3.1407)
    assert any("0,6; 0,6; 0,6" in n for n in out.notes)  # running best, decimal comma


# --------------------------------------------------------------------------- Fig. 4.7
def _fig47_runs(tmp: Path, budgets: str = "[6,12,18]") -> list[Step]:
    search = _step(tmp, "search", "toy_smoke")
    pool = _step(tmp, "best-of-n", "toy_smoke", f"best_of_n.budgets={budgets}")
    d = _materialize(tmp, search)
    for t, vals in enumerate(([0.4, 0.5], [0.7, 0.45], [0.6, None])):
        write_jsonl(d / "search" / f"epoch_{t:03d}.jsonl", [_rec(t, v) for v in vals])
    values = [0.3] * 5 + [0.42] + [0.41] * 6 + [None] * 5 + [0.55]
    write_jsonl(_materialize(tmp, pool) / "best_of_n" / "epoch_000.jsonl", [_rec(0, v) for v in values])
    return [search, pool]


def test_fig4_7_compares_equal_budgets(tmp_path: Path) -> None:
    out = _render(tmp_path, "fig4_7", _fig47_runs(tmp_path))
    pts = {p["budget"]: p for p in out.data["points"]}
    assert [pts[b]["best_of_n"] for b in (6, 12, 18)] == [0.42, 0.42, 0.55]
    assert [pts[b]["search_best_so_far"] for b in (6, 12, 18)] == [0.5, 0.7, 0.7]
    assert [pts[b]["search_epoch_max"] for b in (6, 12, 18)] == [0.5, 0.7, 0.6]
    toy, memoria = out.panels
    assert "toy" in toy.title and all(not s.reference for s in toy.series)
    assert "solo memoria" in memoria.title and memoria.series[0].y == [0.3089, 0.3089, 0.3091]


def test_fig4_7_not_available_when_budgets_and_batches_differ(tmp_path: Path) -> None:
    with pytest.raises(NotAvailable, match="not a multiple"):
        _render(tmp_path, "fig4_7", _fig47_runs(tmp_path, "[5]"))


def test_fig4_7_not_available_when_the_search_is_too_short(tmp_path: Path) -> None:
    with pytest.raises(NotAvailable, match="needs search epoch 3"):
        _render(tmp_path, "fig4_7", _fig47_runs(tmp_path, "[6,24]"))


# --------------------------------------------------------------------------- Table 4.1
def test_tab4_1_reads_the_best_search_idea_and_the_time_to_target(tmp_path: Path) -> None:
    grpo = _step(tmp_path, "search", "grpo_paper", *OPUS)
    nano = _step(tmp_path, "search", "nanogpt_paper", *OPUS)
    write_jsonl(_materialize(tmp_path, grpo) / "search" / "epoch_000.jsonl", [_rec(0, 0.52), _rec(0, 0.61)])
    write_jsonl(_materialize(tmp_path, nano) / "search" / "epoch_000.jsonl", [_rec(0, 1 / 3.2, 3.2)])
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "time_to_target_search.json").write_text(
        json.dumps({"target": 3.28, "reached": True, "training_time_to_target_min": 21.5}), encoding="utf-8"
    )
    (tmp_path / "work" / "time_to_target_baseline.json").write_text(
        json.dumps({"target": 3.28, "reached": False}), encoding="utf-8"
    )
    out = _render(tmp_path, "tab4_1", [grpo, nano], scale="paper")
    rows = _rows(out)
    assert rows["GRPO: búsqueda guiada por ejecución, mejor exactitud"] == (pytest.approx(61.0), 69.4)
    base_label = "GRPO: línea base, exactitud en MATH (`researcher baseline`)"
    assert rows[base_label] == (None, 48.0)  # not re-measured here: only the thesis value
    assert rows["nanoGPT: búsqueda guiada por ejecución, minutos hasta 3,28 en 8×H100"] == (21.5, 19.7)
    assert rows["nanoGPT: línea base, minutos hasta 3,28 en 8×H100"] == (None, 35.9)
    key = next(k for k in rows if k.startswith("nanoGPT: búsqueda, mínima pérdida"))
    assert rows[key] == (pytest.approx(3.2), 3.1407)
    assert any("no alcanzó" in n for n in out.notes) and any("25 minutos fijos" in n for n in out.notes)
    # `researcher baseline` and `researcher time-to-target` write into the search directories (D-RES-26)
    (_materialize(tmp_path, grpo) / "baseline.json").write_text(json.dumps({"value": 0.47}), encoding="utf-8")
    nano_dir = _materialize(tmp_path, nano)
    (nano_dir / "baseline.json").write_text(json.dumps({"value": 1 / 3.3, "metric": 3.3}), encoding="utf-8")
    (nano_dir / "time_to_target_baseline.json").write_text(
        json.dumps({"target": 3.28, "reached": True, "training_time_to_target_min": 36.0}), encoding="utf-8"
    )
    rows = _rows(_render(tmp_path, "tab4_1", [grpo, nano], scale="paper"))
    assert rows[base_label] == (pytest.approx(47.0), 48.0)
    assert rows["nanoGPT: línea base, minutos hasta 3,28 en 8×H100"] == (
        36.0,
        35.9,
    )  # run dir before work dir
    key = next(k for k in rows if k.startswith("nanoGPT: línea base, pérdida"))
    assert rows[key] == (pytest.approx(3.3), 3.255)


def test_tab4_1_toy_rows_have_no_reference(tmp_path: Path) -> None:
    step = _step(tmp_path, "search", "toy_smoke")
    d = _materialize(tmp_path, step)
    write_jsonl(d / "search" / "epoch_000.jsonl", [_rec(0, 0.9)])
    (d / "search" / "search.json").write_text(json.dumps({"beta": 0.351}), encoding="utf-8")
    rows = _rows(_render(tmp_path, "tab4_1", [step]))
    toy = {k: v for k, v in rows.items() if k.startswith("toy")}
    assert sorted(v for v in toy.values()) == [(0.351, None), (0.9, None)]
    assert rows["GRPO: búsqueda guiada por ejecución, mejor exactitud"] == (None, 69.4)


# --------------------------------------------------------------------------- Table 4.2
def test_tab4_2_counts_only_search_ideas(tmp_path: Path) -> None:
    step = _step(tmp_path, "analyze", "grpo_paper", *OPUS)
    recs = [
        _rec(0, 0.5, source="search", category="hyperparameter"),
        _rec(0, None, source="search", category="algorithmic"),
        _rec(1, 0.6, source="search", category="algorithmic"),
        _rec(1, 0.4, source="search", category="algorithmic"),
        _rec(0, 0.9, source="best_of_n", category="hyperparameter"),  # excluded
    ]
    write_jsonl(_materialize(tmp_path, step) / "reports" / "trajectories.jsonl", recs)
    rows = _rows(_render(tmp_path, "tab4_2", [step], scale="paper"))
    assert rows["GRPO · Claude-4.5-Opus · hiperparámetro: proporción"] == (25.0, 3.7)
    assert rows["GRPO · Claude-4.5-Opus · hiperparámetro: mejor"] == (pytest.approx(50.0), 50.4)
    assert rows["GRPO · Claude-4.5-Opus · algorítmica: media"] == (pytest.approx(50.0), 46.5)
    assert rows["nanoGPT · GPT-5 · algorítmica: mejor"] == (None, 3.17)


def test_tab4_2_not_available_without_classification(tmp_path: Path) -> None:
    step = _step(tmp_path, "analyze", "toy_smoke")
    run_dir = _materialize(tmp_path, step)
    with pytest.raises(NotAvailable, match=r"trajectories\.jsonl not found"):
        _render(tmp_path, "tab4_2", [step])
    write_jsonl(run_dir / "reports" / "trajectories.jsonl", [_rec(0, 0.5, source="search")])
    with pytest.raises(NotAvailable, match="no classified search ideas"):
        _render(tmp_path, "tab4_2", [step])


# --------------------------------------------------------------------------- Fig. C.1
def test_fig_c1_mean_and_max_reward_per_epoch(tmp_path: Path) -> None:
    step = _step(tmp_path, "rl", "grpo_paper")
    d = _materialize(tmp_path, step)
    write_jsonl(d / "rl" / "rl_epoch_000.jsonl", [{"reward": r} for r in (0.0, 0.5, 0.4)])
    write_jsonl(d / "rl" / "rl_epoch_001.jsonl", [{"reward": r} for r in (0.3, 0.6)])
    out = _render(tmp_path, "figC_1", [step], scale="paper")
    grpo_mean = next(p for p in out.panels if p.title.startswith("recompensa media") and "GRPO" in p.title)
    measured_series = [s for s in grpo_mean.series if not s.reference]
    assert measured_series[0].y == [pytest.approx(0.3), pytest.approx(0.45)]
    assert {s.label for s in grpo_mean.series if s.reference} == {"Fig. C.1", "texto de C.2.2"}
    rows = _rows(out)
    assert rows[
        "GRPO · claude-opus-5-5 (en lugar de Claude-4.5-Opus): recompensa media, primera época (0)"
    ] == (
        pytest.approx(0.3),
        0.253,
    )
    assert any("solo memoria" in p.title and "nanoGPT" in p.title for p in out.panels)


def test_fig_c1_not_available_without_rl_epochs(tmp_path: Path) -> None:
    step = _step(tmp_path, "rl", "toy_smoke")
    _materialize(tmp_path, step)
    with pytest.raises(NotAvailable, match=r"rl_epoch_000\.jsonl not found"):
        _render(tmp_path, "figC_1", [step])
