"""`researcher baseline` and `researcher time-to-target` (DECISIONS D-RES-26)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from csia.cli import app
from csia.core.config import load_config
from csia.researcher.config import ResearcherRunConfig
from csia.researcher.executor.worker import UnsafeExecutionError, check_isolation
from csia.researcher.measure import run_baseline, time_to_target
from csia.researcher.sandbox import SandboxConfig

ROOT = Path(__file__).resolve().parents[3]
SMOKE = ROOT / "configs" / "researcher" / "toy_smoke.yaml"

# A minimal environment with the nanoGPT time-to-target layout: the protected script checks what each phase
# may see (held-out data only when scoring) and writes the result where _time_to_target.py would.
TTT = """#!/usr/bin/env bash
set -euo pipefail
test -f "$DATA_DIR/train.txt"
if [ "$PHASE" = "train" ]; then
  if [ -n "${HELDOUT_DIR:-}" ]; then echo "heldout visible during training" >&2; exit 3; fi
  bash "$CODE_DIR/run.sh"
  cp "$CODE_DIR/trained.txt" "$WORK_DIR/trained.txt"
else
  test -f "$HELDOUT_DIR/val.txt"
  test -f "$WORK_DIR/trained.txt"
  "${PYTHON:-python}" -c "import json, os, sys; w = os.environ['WORK_DIR']; json.dump({'reached': True, 'target': float(sys.argv[1]), 'training_time_to_target_min': 1.5, 'trained': open(w + '/trained.txt').read().strip()}, open(w + '/time_to_target.json', 'w'))" "$2"
fi
"""
RUN = '#!/usr/bin/env bash\nset -euo pipefail\necho "${MARK:-original}" > "$CODE_DIR/trained.txt"\n'
EVAL = "#!/usr/bin/env bash\n\"${PYTHON:-python}\" -c \"import json, os; json.dump({'loss': 3.3}, open(os.environ['RESULT_PATH'], 'w'))\"\n"


def _env(tmp: Path) -> tuple[Path, Path]:
    root = tmp / "envs" / "tttenv"
    (root / "editable").mkdir(parents=True)
    (root / "protected").mkdir()
    (root / "editable" / "run.sh").write_text(RUN, encoding="utf-8", newline="\n")
    (root / "protected" / "eval.sh").write_text(EVAL, encoding="utf-8", newline="\n")
    (root / "protected" / "time_to_target.sh").write_text(TTT, encoding="utf-8", newline="\n")
    (root / "ENV.md").write_text("Time-to-target test environment.\n", encoding="utf-8")
    (root / "resources.yaml").write_text(
        "name: tttenv\nmetric: {key: loss, value: reciprocal}\nbaseline: {metric: 3.3, source: test}\n"
        "editable: [run.sh]\ndata: [public, heldout]\nresources: {time_limit_s: 60, eval_time_limit_s: 60}\n",
        encoding="utf-8",
    )
    data = tmp / "data"
    (data / "tttenv" / "public").mkdir(parents=True)
    (data / "tttenv" / "heldout").mkdir(parents=True)
    (data / "tttenv" / "public" / "train.txt").write_text("train", encoding="utf-8")
    (data / "tttenv" / "heldout" / "val.txt").write_text("val", encoding="utf-8")
    return root, data


def _cfg(tmp: Path, *extra: str) -> ResearcherRunConfig:
    return load_config(SMOKE, ResearcherRunConfig, [f"run.storage_root={tmp / 'artifacts'}", *extra])


def test_baseline_source_is_trusted_but_llm_code_is_not() -> None:
    weak = SandboxConfig(kind="subprocess")
    check_isolation(weak, "baseline")  # the environment's own shipped code: no LLM wrote it
    check_isolation(weak, "mock")
    with pytest.raises(UnsafeExecutionError):
        check_isolation(weak, "anthropic")


def test_toy_baseline_reproduces_its_beta(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "env=toy")
    run_dir = tmp_path / "run"
    text, out = asyncio.run(run_baseline(cfg, run_dir))
    assert out["status"] == "ok" and out["value"] == pytest.approx(out["beta_configured"], abs=0.01)  # 0.351
    assert json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))["metric"] == out["metric"]
    assert "β configurado" in text and (run_dir / "reports" / "baseline_report.md").exists()
    _, again = asyncio.run(run_baseline(cfg, run_dir))  # idempotent: the finished job is not rerun
    assert again["idea_id"] == out["idea_id"] and again["value"] == out["value"]


def test_time_to_target_runs_two_phases_with_heldout_only_when_scoring(tmp_path: Path) -> None:
    env_root, data = _env(tmp_path)
    cfg = _cfg(tmp_path, f"env={env_root.as_posix()}", f"executor.worker.env_data_dir={data.as_posix()}")
    run_dir = tmp_path / "run"
    out = time_to_target(cfg, run_dir, of="baseline", target=3.28, max_train_s=5, snapshot_every_s=1)
    assert out["reached"] and out["training_time_to_target_min"] == 1.5 and out["target"] == 3.28
    assert out["trained"] == "original"  # the shipped codebase ran, untouched
    prov = out["csia_provenance"]
    assert (
        prov["of"] == "baseline" and prov["source"] == "baseline" and set(prov["phases"]) == {"train", "eval"}
    )
    saved = json.loads((run_dir / "time_to_target_baseline.json").read_text(encoding="utf-8"))
    assert saved["training_time_to_target_min"] == 1.5
    with pytest.raises(ValueError, match="no successful search record"):
        time_to_target(cfg, run_dir, of="best")


def test_time_to_target_best_uses_the_best_ideas_diff(tmp_path: Path) -> None:
    env_root, data = _env(tmp_path)
    cfg = _cfg(tmp_path, f"env={env_root.as_posix()}", f"executor.worker.env_data_dir={data.as_posix()}")
    run_dir = tmp_path / "run"
    (run_dir / "search").mkdir(parents=True)
    (run_dir / "executor" / "results").mkdir(parents=True)
    diff = (
        "--- run.sh\n+++ run.sh\n@@ -1,3 +1,4 @@\n #!/usr/bin/env bash\n set -euo pipefail\n+MARK=improved\n"
        ' echo "${MARK:-original}" > "$CODE_DIR/trained.txt"\n'
    )
    records = [
        {"idea": "worse", "value": 0.1, "x_idea_id": "a"},
        {"idea": "better", "value": 0.5, "x_idea_id": "b"},
        {"idea": "failed", "value": None, "x_idea_id": "c"},
    ]
    (run_dir / "search" / "epoch_000.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    result = {"diff": diff, "executor": {"backend": "mock"}}
    (run_dir / "executor" / "results" / "b.json").write_text(json.dumps(result), encoding="utf-8")
    out = time_to_target(cfg, run_dir, of="best", max_train_s=5)
    assert out["trained"] == "improved" and out["csia_provenance"]["idea"] == "better"
    assert (run_dir / "time_to_target_search.json").exists()
    # LLM-written code never runs in the weak sandbox (docs/SECURITY.md)
    (run_dir / "executor" / "results" / "b.json").write_text(
        json.dumps({**result, "executor": {"backend": "anthropic"}}), encoding="utf-8"
    )
    with pytest.raises(UnsafeExecutionError):
        time_to_target(cfg, run_dir, of="best", max_train_s=5)


def test_time_to_target_needs_the_protocol(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no time-to-target protocol"):
        time_to_target(_cfg(tmp_path, "env=toy"), tmp_path / "run", of="baseline")


def test_cli_dry_runs_write_nothing(tmp_path: Path) -> None:
    runner = CliRunner()
    common = ["-c", str(SMOKE), "--set", f"run.storage_root={tmp_path / 'a'}", "--env", "toy", "--dry-run"]
    res = runner.invoke(app, ["researcher", "baseline", *common])
    assert res.exit_code == 0 and "cost $0" in res.output
    res = runner.invoke(app, ["researcher", "time-to-target", "--of", "best", *common])
    assert res.exit_code == 0 and "no successful search record" in res.output
    assert not (tmp_path / "a").exists()
