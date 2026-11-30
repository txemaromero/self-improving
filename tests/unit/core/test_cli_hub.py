import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from csia.cli import app
from csia.core.hub import check_ids, load_id_list

ROOT = Path(__file__).resolve().parents[3]
runner = CliRunner()


def test_version_and_config_show() -> None:
    assert runner.invoke(app, ["version"]).exit_code == 0
    res = runner.invoke(
        app,
        [
            "config",
            "show",
            "-c",
            str(ROOT / "configs/core/tiny_lm_smoke.yaml"),
            "--set",
            "train.optim.lr=0.5",
        ],
    )
    assert res.exit_code == 0 and "lr: 0.5" in res.output and "scale: smoke" in res.output


def test_train_tiny_dry_run() -> None:
    res = runner.invoke(
        app, ["core", "train-tiny", "-c", str(ROOT / "configs/core/tiny_lm_smoke.yaml"), "--dry-run"]
    )
    assert res.exit_code == 0 and "cost $0" in res.output


@pytest.mark.slow
def test_train_tiny_end_to_end(workdir: Path) -> None:
    """Phase 1 acceptance through the CLI: a tiny model trains on CPU and its loss goes down."""
    res = runner.invoke(
        app,
        [
            "core",
            "train-tiny",
            "-c",
            str(ROOT / "configs/core/tiny_lm_smoke.yaml"),
            "--set",
            "train.budget.value=40",
        ],
    )
    assert res.exit_code == 0, res.output
    summary_files = list((workdir / "artifacts" / "core" / "tiny_lm").glob("*/summary.json"))
    summary = json.loads(summary_files[0].read_text())
    assert summary["loss_decreased"] and summary["final_loss"] < 0.5 * summary["initial_loss"]
    run_dir = Path(summary["run_dir"])
    for name in ("config.resolved.yaml", "manifest.json", "metrics.jsonl", "final/config.json"):
        assert (run_dir / name).exists(), name


def test_check_ids_with_fake_api() -> None:
    class FakeApi:
        def repo_info(self, repo_id: str, repo_type: str) -> SimpleNamespace:
            if repo_id == "missing/x":
                raise FileNotFoundError("404")
            return SimpleNamespace(
                card_data={"license": "apache-2.0"}, gated="manual" if "llama" in repo_id else False
            )

    res = check_ids([("dataset", "ok/x"), ("model", "meta-llama/m"), ("dataset", "missing/x")], api=FakeApi())
    assert [r.exists for r in res] == [True, True, False]
    assert res[0].license == "apache-2.0" and res[1].gated == "manual" and "404" in (res[2].error or "")


def test_id_list_file_parses() -> None:
    ids = load_id_list(ROOT / "configs/core/hf_ids.yaml")
    assert ("dataset", "Zyphra/dclm-dedup") in ids and ("model", "Qwen/Qwen2.5-Math-1.5B") in ids


def test_network_is_blocked_in_tests() -> None:
    with pytest.raises(RuntimeError, match="network access attempted"):
        socket.create_connection(("example.com", 80), timeout=1)
