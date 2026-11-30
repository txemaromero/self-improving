"""End-to-end SBP smoke pipeline on CPU with MockLLM judges."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from csia.cli import app
from csia.core.data import read_jsonl, read_sharded_jsonl
from csia.core.train import IGNORE_INDEX

ROOT = Path(__file__).resolve().parents[2]
# half of scale200b_smoke.yaml, same proportions: budget = 20 × D_pretrain, 37.5 % synthetic
SMALL = [
    "data.split.d_pretrain_tokens=3072",
    "data.split.oracle_tokens=61440",
    "pretrain.budget_tokens=61440",
    "pretrain.synth_tokens=23040",
]


def _args(workdir: Path, *extra: str, command: str = "run") -> list[str]:
    out = ["sbp", command, "-c", str(ROOT / "configs" / "sbp" / "scale200b_smoke.yaml")]
    for s in [*SMALL, f"run.storage_root={workdir / 'artifacts'}", *extra]:
        out += ["--set", s]
    return out


@pytest.mark.integration
@pytest.mark.slow
def test_sbp_smoke_pipeline(workdir: Path) -> None:
    res = CliRunner().invoke(app, _args(workdir))
    assert res.exit_code == 0, res.output
    run_dir = next((workdir / "artifacts" / "sbp" / "sbp-200b").iterdir())
    stages = run_dir / "stages"
    summary = json.loads((run_dir / "reports" / "summary.json").read_text(encoding="utf-8"))

    # compute matching (§3.4.2): identical steps and tokens for every arm
    arms = summary["arms"]
    assert {"baseline", "oracle", "sbp"} <= set(arms)
    assert len({a["total_tokens"] for a in arms.values()}) == 1
    assert len({a["steps"] for a in arms.values()}) == 1
    assert arms["baseline"]["real_repetitions"] == pytest.approx(20.0, rel=0.05)
    assert arms["sbp"]["synthetic_pool_used"] <= 1.0  # no synthetic block is ever repeated

    # D_ST: pairs above α, no self-pairs, ids inside D_pretrain
    n_docs = sum(1 for _ in read_sharded_jsonl(stages / "split" / "d_pretrain"))
    pairs = list(read_jsonl(summary["pairing"]["pairs_path"]))
    assert pairs and all(p["d1"] != p["d2"] and p["sim"] > 0.75 for p in pairs)
    assert all(0 <= p["d1"] < n_docs and 0 <= p["d2"] < n_docs for p in pairs)

    # synthesizer-tuning masks d1 and <sep> (Eq. 3.3)
    from csia.core.data import PackedDataset
    from csia.core.models import load_tokenizer
    from csia.sbp.synth.format import SEP
    from csia.sbp.synth.synthesizer_tune import PairSource, load_pairs

    tok = load_tokenizer(stages / "tokenizer" / "tokenizer")
    sep = tok.convert_tokens_to_ids(SEP)
    src = PairSource(
        "pairs",
        PackedDataset(stages / "pack" / "d_pretrain"),
        load_pairs(summary["pairing"]["pairs_path"]),
        sep_id=sep,
        eos_id=tok.eos_token_id,
        pad_id=tok.pad_token_id,
        seq_len=256,
    )
    ex = src.example(0)
    cut = int((ex["input_ids"] == sep).nonzero()[0][0])
    assert (ex["labels"][: cut + 1] == IGNORE_INDEX).all() and ex["labels"][cut + 1] != IGNORE_INDEX

    # synthesis: every kept document passed the repetition filter; provenance recorded
    syn = list(read_sharded_jsonl(stages / "synthesize" / "synthetic"))
    assert syn and all(0 <= r["d1"] < n_docs for r in syn)
    assert (Path(summary["synth_tune"]["final_dir"]) / "sbp_provenance.json").exists()
    assert Counter(r["id"] for r in syn).most_common(1)[0][1] == 1

    # evaluation and report
    assert {"baseline", "oracle", "sbp"} <= set(summary["eval"]["results"])
    report = (run_dir / "reports" / "report.md").read_text(encoding="utf-8")
    assert "Referencia (memoria)" in report


def test_sbp_dry_run(workdir: Path) -> None:
    res = CliRunner().invoke(app, [*_args(workdir), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "steps per arm" in res.output and "never repeated" in res.output
    assert not (workdir / "artifacts").exists()


def test_sbp_rejects_external_generator(workdir: Path) -> None:
    res = CliRunner().invoke(
        app, _args(workdir, "synthesize.generate.model=meta-llama/Llama-3-70B", command="prep")
    )
    assert res.exit_code != 0
