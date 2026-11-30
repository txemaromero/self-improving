"""Prepared environment data: public data in run and eval, held-out data in eval only (envs/README.md)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path

import pytest

from csia.core.config.schema import LLMConfig
from csia.core.llm import LLMClient
from csia.researcher.env.base import load_env
from csia.researcher.executor.config import ExecutorConfig
from csia.researcher.executor.service import Executor

RUN = """#!/usr/bin/env bash
set -euo pipefail
test -f "$DATA_DIR/train.txt"
if [ -n "${HELDOUT_DIR:-}" ]; then echo "heldout visible during run" >&2; exit 3; fi
cat "$DATA_DIR/train.txt" > "$OUTPUT_DIR/seen.txt"
"""
EVAL = """#!/usr/bin/env bash
set -euo pipefail
test -f "$HELDOUT_DIR/val.txt"
test -f "$DATA_DIR/train.txt"
"${PYTHON:-python}" -c "import json, os; json.dump({'score': float(open(os.environ['HELDOUT_DIR'] + '/val.txt').read()), 'elapsed': float(os.environ['RUN_ELAPSED_S'])}, open(os.environ['RESULT_PATH'], 'w'))"
"""


def _env(tmp: Path) -> Path:
    root = tmp / "envs" / "dataenv"
    (root / "editable").mkdir(parents=True)
    (root / "protected").mkdir()
    (root / "editable" / "run.sh").write_text(RUN, encoding="utf-8", newline="\n")
    (root / "protected" / "eval.sh").write_text(EVAL, encoding="utf-8", newline="\n")
    (root / "ENV.md").write_text("Data test environment.\n", encoding="utf-8")
    (root / "resources.yaml").write_text(
        "name: dataenv\nmetric: {key: score}\nbaseline: {metric: 0.1, source: test}\neditable: [run.sh]\n"
        "data: [public, heldout]\nresources: {time_limit_s: 60, eval_time_limit_s: 60}\n",
        encoding="utf-8",
    )
    return root


def _executor(tmp: Path, env_root: Path, data_root: Path | None) -> Executor:
    client = LLMClient.from_config(
        LLMConfig(backend="mock", retry_initial_s=0, retry_max_s=0, cache_dir=None)
    )
    cfg = ExecutorConfig.model_validate(
        {"worker": {"env_data_dir": str(data_root) if data_root else None, "work_dir": str(tmp / "work")}}
    )
    return Executor(load_env(env_root), client, tmp / "store", cfg)


def test_data_mounts_public_in_run_heldout_only_in_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_root = _env(tmp_path)
    data = tmp_path / "data"
    (data / "dataenv" / "public").mkdir(parents=True)
    (data / "dataenv" / "heldout").mkdir(parents=True)
    (data / "dataenv" / "public" / "train.txt").write_text("train", encoding="utf-8")
    (data / "dataenv" / "heldout" / "val.txt").write_text("0.75", encoding="utf-8")
    mode_before = (data / "dataenv" / "public").stat().st_mode
    monkeypatch.delenv("CSIA_ENV_DATA", raising=False)
    ex = _executor(tmp_path, env_root, data)
    diff = "--- run.sh\n+++ run.sh\n@@ -1,2 +1,3 @@\n #!/usr/bin/env bash\n+# a harmless change\n set -euo pipefail\n"
    rec = asyncio.run(ex.execute_diff(diff, idea="test", source="mock"))
    assert rec.status == "ok", rec.reason
    assert rec.value == pytest.approx(0.75)
    result = json.loads((tmp_path / "store" / "results" / f"{rec.idea_id}.json").read_text(encoding="utf-8"))
    assert result["value"] == pytest.approx(0.75)
    # the user's data directory keeps its permissions (no chmod of originals)
    assert stat.S_IMODE((data / "dataenv" / "public").stat().st_mode) == stat.S_IMODE(mode_before)
    assert os.access(data / "dataenv" / "public" / "train.txt", os.W_OK)


def test_missing_prepared_data_is_a_failure_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_root = _env(tmp_path)
    monkeypatch.delenv("CSIA_ENV_DATA", raising=False)
    ex = _executor(tmp_path, env_root, None)
    diff = "--- run.sh\n+++ run.sh\n@@ -1,2 +1,3 @@\n #!/usr/bin/env bash\n+# a harmless change\n set -euo pipefail\n"
    rec = asyncio.run(ex.execute_diff(diff, idea="test", source="mock"))
    assert rec.value is None and "CSIA_ENV_DATA" in (rec.reason or "")
