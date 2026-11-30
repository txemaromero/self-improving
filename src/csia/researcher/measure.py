"""Measurements outside the search loop (DECISIONS D-RES-26).

* ``run_baseline``: β, the value of the unmodified codebase (Algorithm 1's threshold and the "baseline" rows of
  Table 4.1). The thesis gives β for GRPO (0.48) and nanoGPT (3.255, Fig. 4.3 caption L3063–3064), but measured
  on hardware it does not name (envs/README.md N-9); this re-measures it on yours. The codebase is the
  environment's own ``editable/`` tree, so no LLM is involved and the job's source is ``"baseline"``.
* ``time_to_target``: training minutes to a target validation loss, for the baseline or the best search
  solution (nanoGPT, Table 4.1; thesis L2967–2969, L3354–3357). It runs the environment's protected
  ``time_to_target.sh`` in two sandboxes, as envs/README.md N-7 prescribes: ``PHASE=train`` sees the code,
  a writable work directory and the public data; ``PHASE=eval`` additionally sees the held-out data. The best
  solution is LLM-written code, so the isolation policy of the executor applies (docs/SECURITY.md).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Literal

from csia.core.config.schema import LLMConfig
from csia.core.eval import Measured, Report, load_references
from csia.core.storage import get_storage
from csia.researcher.config import ResearcherRunConfig
from csia.researcher.env.base import load_env
from csia.researcher.executor.diffs import ParsedDiff, parse_diff
from csia.researcher.executor.implementer import BASELINE_IDEA, Implementer
from csia.researcher.executor.service import Executor
from csia.researcher.executor.worker import Worker, check_isolation, safe_extract, verify_tree
from csia.researcher.runner import make_client
from csia.researcher.sandbox import Limits, Mount
from csia.researcher.sandbox.base import copy_tree_read_only

REFERENCES = Path(__file__).with_name("references.yaml")
TIME_TO_TARGET_SCRIPT = "time_to_target.sh"
# Thesis baselines (Fig. 4.3 caption, L3063–3064), keyed by environment: the reference of the measured metric.
BASELINE_REFS = {"grpo": "baseline/grpo/accuracy", "nanogpt": "baseline/nanogpt/val_loss"}


def _no_llm_client(cfg: ResearcherRunConfig) -> Any:
    """The executor needs a client object; the baseline and time-to-target never call it."""
    return make_client(LLMConfig(backend="mock", cache_dir=None), cfg)


def _title(cfg: ResearcherRunConfig, what: str) -> str:
    return f"Investigador — {cfg.run.name} ({cfg.env}, escala {cfg.run.scale.value}): {what}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- β
async def run_baseline(cfg: ResearcherRunConfig, run_dir: Path) -> tuple[str, dict[str, Any]]:
    """Run and evaluate the unmodified codebase; writes ``baseline.json`` and ``reports/baseline_report.md``."""
    env = load_env(cfg.env)
    executor = Executor(env, _no_llm_client(cfg), run_dir / "executor", cfg.executor)
    rec = await executor.execute_baseline()
    spec = env.spec
    refs = load_references(REFERENCES)
    ref = refs.get(BASELINE_REFS[spec.name]) if spec.name in BASELINE_REFS else None
    rep = Report(_title(cfg, "línea base (código sin modificar)"))
    rep.add(f"{spec.metric.key} de la línea base", None if rec.metric is None else Measured(rec.metric), ref)
    rep.add("value de la línea base (β medido)", None if rec.value is None else Measured(rec.value))
    rep.notes.append(
        f"β configurado del entorno (resources.yaml, {spec.baseline.source}): {spec.beta:.6g}. "
        f"Estado de la ejecución: {rec.status}" + (f" ({rec.reason})" if rec.reason else "") + "."
    )
    if ref is not None:
        rep.notes.append(
            "La memoria no dice en qué hardware midió su línea base (envs/README.md N-9): compárese con cautela."
        )
    payload = {
        "env": spec.name,
        "status": rec.status,
        "reason": rec.reason,
        "metric_key": spec.metric.key,
        "metric": rec.metric,
        "value": rec.value,
        "beta_configured": spec.beta,
        "idea_id": rec.idea_id,
        "durations": rec.durations,
    }
    _write_json(run_dir / "baseline.json", payload)
    text = rep.to_markdown()
    out = run_dir / "reports" / "baseline_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return text, payload


# --------------------------------------------------------------------------- time to target
def best_search_record(run_dir: Path) -> dict[str, Any]:
    """The search record with the highest value (``search/epoch_*.jsonl``), with its executor result."""
    best: dict[str, Any] | None = None
    for path in sorted((run_dir / "search").glob("epoch_*.jsonl")):
        if ".ideas" in path.name:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("value") is not None and (best is None or rec["value"] > best["value"]):
                best = rec
    if best is None:
        raise ValueError(
            f"no successful search record under {run_dir / 'search'}: run `researcher search` first"
        )
    result = run_dir / "executor" / "results" / f"{best['x_idea_id']}.json"
    if not result.exists():
        raise ValueError(f"missing executor result {result} for the best search idea")
    return {**best, "result": json.loads(result.read_text(encoding="utf-8"))}


def _phase_limits(base: Limits, timeout_s: float | None) -> Limits:
    if timeout_s is None:
        return base
    return dataclasses.replace(base, wall_time_s=timeout_s, cpu_time_s=None)


def time_to_target(
    cfg: ResearcherRunConfig,
    run_dir: Path,
    *,
    of: Literal["baseline", "best"],
    target: float = 3.28,  # thesis L2957
    max_train_s: float = 3600.0,  # envs/README.md N-7: the 25-minute cap lifted
    snapshot_every_s: float = 30.0,  # envs/README.md N-7
    train_timeout_s: float | None = None,
    eval_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Training time to ``target`` of the baseline or of the best search solution (Table 4.1, D-RES-26).

    Writes ``time_to_target_{baseline,search}.json`` in ``run_dir``: the protected script's result plus the
    provenance of the code that ran. Default sandbox timeouts: the training cap plus an hour, and the
    environment's evaluation limit times 10 (the bisection evaluates O(log n) snapshots).
    """
    env = load_env(cfg.env)
    spec = env.spec
    if not (env.protected_dir / TIME_TO_TARGET_SCRIPT).exists():
        raise ValueError(
            f"environment {spec.name!r} has no time-to-target protocol (protected/{TIME_TO_TARGET_SCRIPT})"
        )
    if of == "baseline":
        diff, source, idea = "", "baseline", BASELINE_IDEA
    else:
        best = best_search_record(run_dir)
        diff, idea = best["result"].get("diff") or "", best["idea"]
        source = str(best["result"].get("executor", {}).get("backend") or "external")
    check_isolation(cfg.executor.sandbox, source)  # LLM-written code runs only in a real sandbox

    implementer = Implementer(
        env, _no_llm_client(cfg), get_storage(run_dir / "executor"), cfg.executor.implementer
    )
    worker = Worker(implementer.storage, cfg.executor.worker, cfg.executor.sandbox)
    sandbox = worker.sandbox_for(env)
    m_public, m_heldout = worker.data_mounts(spec)
    with tempfile.TemporaryDirectory(prefix="csia-ttt-") as tmp_s:
        tmp = Path(tmp_s)
        code, work, prot, logs = tmp / "code", tmp / "work", tmp / "protected", tmp / "logs"
        data = implementer.package(parse_diff(diff) if diff else ParsedDiff([]))  # empty: the shipped code
        safe_extract(
            data,
            code,
            max_entries=cfg.executor.worker.max_zip_entries,
            max_bytes=cfg.executor.worker.max_extracted_bytes,
        )
        work.mkdir()
        logs.mkdir()
        copy_tree_read_only(env.protected_dir, prot)
        hashes = env.protected_hashes()
        m_code_rw, m_work, m_prot = (
            Mount(code, "/work/code", read_only=False),
            Mount(work, "/work/ttt", read_only=False),
            Mount(prot, "/work/protected", read_only=True),
        )
        args = f"--target {target} --snapshot-every-s {snapshot_every_s} --max-train-s {max_train_s}"
        command = f'bash "$PROTECTED_DIR/{TIME_TO_TARGET_SCRIPT}" {args}'
        phases: dict[str, Any] = {}
        for phase in ("train", "eval"):
            problems = verify_tree(prot, hashes)
            if problems:
                raise RuntimeError(
                    "protected files changed (time to target refused): " + "; ".join(problems[:5])
                )
            mounts = [
                m_code_rw if phase == "train" else Mount(code, "/work/code", read_only=True),
                m_work,
                m_prot,
            ]
            env_vars = {
                "PHASE": phase,
                "PROTECTED_DIR": sandbox.guest_path(m_prot),
                "CODE_DIR": sandbox.guest_path(mounts[0]),
                "WORK_DIR": sandbox.guest_path(m_work),
            }
            if m_public is not None:
                mounts.append(m_public)
                env_vars["DATA_DIR"] = sandbox.guest_path(m_public)
            if phase == "eval" and m_heldout is not None:  # held-out data only for scoring (N-6)
                mounts.append(m_heldout)
                env_vars["HELDOUT_DIR"] = sandbox.guest_path(m_heldout)
            base = Limits.from_resources(
                spec.resources,
                phase="run" if phase == "train" else "eval",
                max_procs=cfg.executor.sandbox.max_procs,
            )
            default_timeout = max_train_s + 3600.0 if phase == "train" else base.wall_time_s * 10
            timeout = (train_timeout_s if phase == "train" else eval_timeout_s) or default_timeout
            res = sandbox.run(
                command,
                workdir=code if phase == "train" else work,
                env=env_vars,
                limits=_phase_limits(base, timeout),
                mounts=mounts,
                log_dir=logs,
                name=f"ttt-{phase}",
            )
            phases[phase] = res.to_json()
            if not res.ok:
                why = "timed out" if res.timed_out else (res.killed_reason or f"exit status {res.returncode}")
                raise RuntimeError(f"time-to-target {phase} phase failed ({why}): {res.stderr_tail[-400:]}")
        after = verify_tree(prot, hashes)
        if after:
            raise RuntimeError("protected files changed during time to target: " + "; ".join(after[:5]))
        out_file = work / "time_to_target.json"
        if not out_file.exists():
            raise RuntimeError("the time-to-target script wrote no time_to_target.json")
        result = json.loads(out_file.read_text(encoding="utf-8"))
    payload = {
        **result,
        "csia_provenance": {
            "of": of,
            "env": spec.name,
            "idea": idea,
            "source": source,
            "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
            "sandbox": sandbox.kind,
            "phases": {
                k: {kk: v.get(kk) for kk in ("returncode", "duration_s", "timed_out")}
                for k, v in phases.items()
            },
        },
    }
    _write_json(run_dir / f"time_to_target_{'baseline' if of == 'baseline' else 'search'}.json", payload)
    return payload
