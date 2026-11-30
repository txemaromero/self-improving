"""Implementer: natural-language idea → patched codebase in the "pending" bucket (§4.2.2, Fig. 4.1).

Thesis (L3001–3009): "The user submits a batch of natural language ideas. … we prompt the code execution LLM
with both the idea and the baseline codebase to sample 10 code diff files in parallel. For each code diff file,
if the generated diff file cannot be patched into the original codebase, we provide the patch log and ask the
model to revise its generation. We repeat this self-revision for a maximum of 2 times. We then return the first
code diff file that patches successfully. The patched codebase is submitted to a cloud bucket as a .zip file."

Implementation:

* ``n_samples`` (10) requests with ``sample_index`` 0…9 and ``tag="researcher/implement"`` run concurrently;
* each answer goes through extract → parse → validate → ``patch --dry-run`` on a fresh copy;
  on failure the checker/patch log goes back with ``tag="researcher/revise"``, at most ``max_revisions`` (2) times;
* "first" = the successful sample with the **lowest sample index** (DECISIONS D-RES-10), not arrival order;
* the patched codebase is zipped deterministically to ``pending/<idea_id>.zip``; ``pending/<idea_id>.json``
  (idea, diff, executor model, every attempt and log, chosen sample, environment digest) is written last;
* if every sample fails, ``results/<idea_id>.json`` records ``value = None`` with ``implementation_failed``.

Only patch/validation failures are fed back to the model; runtime errors never are (D-RES-11).
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.core.llm import BudgetExceeded, LLMClient, LLMRequest
from csia.core.storage import Storage, get_storage
from csia.researcher.env.base import EnvDir, iter_files, render_codebase, tree_digest
from csia.researcher.executor.config import ExecutorConfig, ImplementerConfig
from csia.researcher.executor.diffs import (
    DiffError,
    ParsedDiff,
    apply_diff,
    dry_run_on_copy,
    extract_diff,
    parse_diff,
    validate_diff,
)
from csia.researcher.executor.prompts import render_prompt
from csia.researcher.executor.queue import (
    IDEAS,
    Status,
    build_record,
    env_digest,
    make_idea_id,
    now,
    pending_meta_path,
    pending_zip_path,
    read_json,
    result_path,
    write_json,
)

BASELINE_IDEA = "[baseline] unmodified codebase"  # idea text of the baseline job (D-RES-26)
log = logging.getLogger(__name__)

TAG_IMPLEMENT = "researcher/implement"
TAG_REVISE = "researcher/revise"
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


class ImplementationError(RuntimeError):
    pass


def zip_tree(root: Path) -> bytes:
    """Deterministic zip of a tree (sorted entries, fixed timestamps and modes) so equal code hashes equally."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in iter_files(root):
            if (root / rel).is_symlink():
                raise ImplementationError(f"refusing to package symbolic link {rel}")
            info = zipfile.ZipInfo(rel, date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, (root / rel).read_bytes())
    return buf.getvalue()


@dataclass
class CheckResult:
    ok: bool
    stage: str  # "extract" | "parse" | "validate" | "patch" | "ok"
    log: str
    diff_text: str | None
    parsed: ParsedDiff | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class Implementation:
    idea_id: str
    idea: str
    ok: bool
    chosen_sample: int | None
    diff: str | None
    samples: list[dict[str, Any]]
    zip_path: str | None = None
    meta_path: str | None = None
    result_path: str | None = None
    reused: bool = False


@dataclass
class _IdeaState:
    succeeded: set[int] = field(default_factory=set)


class Implementer:
    """The Implementer service of Fig. 4.1 ("multi-threaded LLM API query")."""

    def __init__(
        self,
        env: EnvDir,
        client: LLMClient,
        storage: Storage,
        cfg: ImplementerConfig | None = None,
        *,
        patch_bin: str | None = None,
    ) -> None:
        self.env = env
        self.client = client
        self.storage = storage
        self.cfg = cfg or ImplementerConfig()
        self.patch_bin = patch_bin
        self.codebase = render_codebase(
            env.editable_dir, line_numbers=self.cfg.line_numbers, exclude=env.spec.render_exclude
        )
        self.task = env.description().strip()
        self.protected_hashes = env.protected_hashes()
        self.digest = env_digest(env)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ prompts
    def _values(self, idea: str) -> dict[str, str]:
        numbered = self.cfg.line_numbers
        return {
            "task": self.task,
            "codebase": self.codebase.rstrip("\n"),
            "idea": idea.strip(),
            "editable": ", ".join(f"`{p}`" for p in self.env.spec.editable),
            "run": self.env.spec.run,
            "line_number_note": (
                'Every line is prefixed with its line number and "| "; these prefixes are for reference only '
                "and are not part of the files. "
                if numbered
                else ""
            ),
            "line_number_hint": " (without the line-number prefixes)" if numbered else "",
        }

    def implement_prompt(self, idea: str) -> str:
        return render_prompt(self.cfg.implement_prompt, **self._values(idea))

    def revise_prompt(self, idea: str, previous_diff: str, patch_log: str) -> str:
        values = self._values(idea) | {
            "previous_diff": previous_diff.strip("\n"),
            "patch_log": patch_log.strip("\n") or "(no output)",
        }
        return render_prompt(self.cfg.revise_prompt, **values)

    def _request(self, prompt: str, *, sample_index: int, tag: str) -> LLMRequest:
        return LLMRequest.from_prompt(
            prompt,
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            sample_index=sample_index,
            tag=tag,
        )

    # ------------------------------------------------------------------ checking one answer
    def check(self, text: str) -> CheckResult:
        """extract → parse → validate → ``patch --dry-run`` on a fresh copy of the touched files."""
        diff_text = extract_diff(text)
        if diff_text is None:
            return CheckResult(
                False,
                "extract",
                "error: no unified diff was found in the answer (expected one ```diff fenced block)",
                None,
                None,
            )
        try:
            parsed = parse_diff(diff_text, repair_counts=self.cfg.repair_hunk_counts)
        except DiffError as exc:
            return CheckResult(False, "parse", f"error: {exc}", diff_text, None)
        validation = validate_diff(
            parsed, self.env, max_files=self.cfg.max_diff_files, max_bytes=self.cfg.max_diff_bytes
        )
        if not validation.ok:
            return CheckResult(
                False,
                "validate",
                "The diff was rejected before patching:\n" + validation.log(),
                diff_text,
                parsed,
                validation.warnings,
            )
        result = dry_run_on_copy(
            self.env.editable_dir, parsed, patch_bin=self.patch_bin, timeout_s=self.cfg.patch_timeout_s
        )
        logs = result.log + "".join(f"\nwarning: {w}" for w in validation.warnings)
        return CheckResult(
            result.ok, "ok" if result.ok else "patch", logs, diff_text, parsed, validation.warnings
        )

    # ------------------------------------------------------------------ one sample (≤ 1 + max_revisions attempts)
    async def _sample(self, idea: str, i: int, state: _IdeaState) -> dict[str, Any]:
        attempts: list[dict[str, Any]] = []
        prompt, tag = self.implement_prompt(idea), TAG_IMPLEMENT
        for revision in range(self.cfg.max_revisions + 1):
            try:
                completion = await self.client.complete(self._request(prompt, sample_index=i, tag=tag))
            except BudgetExceeded:
                raise
            except Exception as exc:  # the client already retried transient errors
                attempts.append(
                    {
                        "sample_index": i,
                        "revision": revision,
                        "tag": tag,
                        "ok": False,
                        "stage": "llm_error",
                        "log": f"{type(exc).__name__}: {exc}",
                    }
                )
                break
            check = await asyncio.to_thread(self.check, completion.text)
            attempts.append(
                {
                    "sample_index": i,
                    "revision": revision,
                    "tag": tag,
                    "ok": check.ok,
                    "stage": check.stage,
                    "log": check.log,
                    "diff": check.diff_text,
                    "answer": completion.text,
                    "model": completion.model,
                    "usage": [completion.usage.input_tokens, completion.usage.output_tokens],
                    "cost_usd": completion.cost_usd,
                    "cached": completion.cached,
                    "finish_reason": completion.finish_reason,
                }
            )
            if check.ok and check.parsed is not None:
                with self._lock:
                    state.succeeded.add(i)
                return {"sample_index": i, "ok": True, "attempts": attempts, "_parsed": check.parsed}
            if revision == self.cfg.max_revisions:
                break
            if self.cfg.skip_unneeded_revisions:
                with self._lock:
                    lower_won = any(j < i for j in state.succeeded)
                if lower_won:
                    attempts[-1]["note"] = (
                        "remaining revisions skipped: a lower-index sample already succeeded"
                    )
                    break
            previous = (
                check.diff_text
                if check.diff_text is not None
                else completion.text[: self.cfg.previous_answer_chars]
            )
            prompt, tag = self.revise_prompt(idea, previous, check.log), TAG_REVISE
        return {"sample_index": i, "ok": False, "attempts": attempts}

    # ------------------------------------------------------------------ packaging
    def package(self, parsed: ParsedDiff) -> bytes:
        """Apply the diff for real on a fresh copy of the editable tree and zip the result."""
        with tempfile.TemporaryDirectory(prefix="csia-pkg-") as tmp:
            code = Path(tmp) / "code"
            shutil.copytree(
                self.env.editable_dir,
                code,
                symlinks=False,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            if not parsed.files:  # the baseline: the editable tree as shipped (submit_baseline)
                return zip_tree(code)
            result = apply_diff(
                code, parsed, dry_run=False, patch_bin=self.patch_bin, timeout_s=self.cfg.patch_timeout_s
            )
            if not result.ok:
                raise ImplementationError(f"diff passed the dry run but failed to apply:\n{result.log}")
            return zip_tree(code)

    def _env_meta(self) -> dict[str, Any]:
        return {
            "name": self.env.spec.name,
            "root": str(self.env.root),
            "digest": self.digest,
            "protected_digest": tree_digest(self.protected_hashes),
            "protected_hashes": self.protected_hashes,
        }

    def _executor_meta(self, source: str | None = None) -> dict[str, Any]:
        return {
            "backend": source or self.client.config.backend,
            "model": self.cfg.model or self.client.config.model,
            "implement_prompt": self.cfg.implement_prompt,
            "revise_prompt": self.cfg.revise_prompt,
        }

    def _publish(
        self,
        idea_id: str,
        idea: str,
        parsed: ParsedDiff,
        chosen: int | None,
        samples: list[dict[str, Any]],
        executor: dict[str, Any],
    ) -> Implementation:
        data = self.package(parsed)
        zip_sha = hashlib.sha256(data).hexdigest()
        diff = parsed.render()
        meta: dict[str, Any] = {
            "idea_id": idea_id,
            "idea": idea,
            "env": self._env_meta(),
            "diff": diff,
            "diff_sha256": parsed.sha256(),
            "warnings": parsed.warnings,
            "chosen_sample": chosen,
            "executor": executor,
            "n_samples": self.cfg.n_samples,
            "max_revisions": self.cfg.max_revisions,
            "samples": samples,
            "zip_path": pending_zip_path(idea_id),
            "zip_sha256": zip_sha,
            "zip_bytes": len(data),
            "created": now(),
        }
        self.storage.write_bytes(pending_zip_path(idea_id), data)
        write_json(self.storage, pending_meta_path(idea_id), meta)  # written last: the commit marker
        return Implementation(
            idea_id,
            idea,
            True,
            chosen,
            diff,
            samples,
            pending_zip_path(idea_id),
            pending_meta_path(idea_id),
        )

    # ------------------------------------------------------------------ public API
    def idea_id(self, idea: str) -> str:
        return make_idea_id(self.env.spec.name, idea)

    def existing(self, idea_id: str, idea: str) -> Implementation | None:
        """Resume: an idea already implemented (pending) or already finished (results) is not redone."""
        if self.storage.exists(result_path(idea_id)):
            rec = read_json(self.storage, result_path(idea_id))
            ok = rec.get("status") != Status.IMPLEMENTATION_FAILED.value
            samples = rec.get("implementation", {}).get("samples", [])
            return Implementation(
                idea_id,
                idea,
                ok,
                rec.get("chosen_sample"),
                rec.get("diff"),
                samples,
                result_path=result_path(idea_id),
                reused=True,
            )
        if self.storage.exists(pending_meta_path(idea_id)):
            meta = read_json(self.storage, pending_meta_path(idea_id))
            return Implementation(
                idea_id,
                idea,
                True,
                meta.get("chosen_sample"),
                meta.get("diff"),
                meta.get("samples", []),
                meta.get("zip_path"),
                pending_meta_path(idea_id),
                reused=True,
            )
        return None

    async def implement(self, idea: str, *, idea_id: str | None = None) -> Implementation:
        """Implement one idea (or return its existing implementation)."""
        iid = idea_id or self.idea_id(idea)
        prior = self.existing(iid, idea)
        if prior is not None:
            return prior
        state = _IdeaState()
        outcomes = await asyncio.gather(*(self._sample(idea, i, state) for i in range(self.cfg.n_samples)))
        parsed_by_index = {o["sample_index"]: o.pop("_parsed") for o in outcomes if o["ok"]}
        samples = sorted(outcomes, key=lambda o: o["sample_index"])
        executor = self._executor_meta()
        for idx in sorted(parsed_by_index):  # D-RES-10: the lowest successful sample index wins
            try:
                impl = self._publish(iid, idea, parsed_by_index[idx], idx, samples, executor)
            except ImplementationError as exc:  # pragma: no cover - the dry run makes this very unlikely
                log.warning("idea %s sample %d: %s", iid, idx, exc)
                samples[idx]["ok"] = False
                samples[idx]["attempts"][-1]["log"] += f"\n{exc}"
                continue
            log.info("idea %s implemented with sample %d", iid, idx)
            return impl
        n_attempts = sum(len(s["attempts"]) for s in samples)
        meta = {
            "idea_id": iid,
            "idea": idea,
            "env": self._env_meta(),
            "executor": executor,
            "n_samples": self.cfg.n_samples,
            "max_revisions": self.cfg.max_revisions,
            "samples": samples,
            "created": now(),
        }
        reason = (
            f"no applicable diff in {self.cfg.n_samples} samples "
            f"({n_attempts} attempts, at most {self.cfg.max_revisions} revisions each)"
        )
        record = build_record(meta, None, status=Status.IMPLEMENTATION_FAILED.value, reason=reason)
        write_json(self.storage, result_path(iid), record)
        log.info("idea %s: implementation failed (%s)", iid, reason)
        return Implementation(iid, idea, False, None, None, samples, result_path=result_path(iid))

    async def implement_many(
        self, ideas: Sequence[str], idea_ids: Sequence[str] | None = None
    ) -> list[Implementation]:
        ids = list(idea_ids) if idea_ids is not None else [self.idea_id(i) for i in ideas]
        sem = asyncio.Semaphore(self.cfg.max_concurrent_ideas)

        async def one(idea: str, iid: str) -> Implementation:
            async with sem:
                return await self.implement(idea, idea_id=iid)

        return list(await asyncio.gather(*(one(i, iid) for i, iid in zip(ideas, ids, strict=True))))

    def submit_baseline(self) -> Implementation:
        """The unmodified codebase as a job: measures β (the environment's own baseline, D-RES-26).

        No diff and no LLM; the code is the environment's shipped ``editable/`` tree, so its source is
        ``"baseline"``, which the isolation policy treats like the mock (it is not LLM-written).
        """
        iid = make_idea_id(self.env.spec.name, BASELINE_IDEA)
        prior = self.existing(iid, BASELINE_IDEA)
        if prior is not None:
            return prior
        attempt = {
            "sample_index": 0,
            "revision": 0,
            "tag": "baseline",
            "ok": True,
            "stage": None,
            "log": "",
            "diff": "",
        }
        samples = [{"sample_index": 0, "ok": True, "attempts": [attempt]}]
        executor = self._executor_meta("baseline") | {"model": None}
        return self._publish(iid, BASELINE_IDEA, ParsedDiff([]), 0, samples, executor)

    def submit_diff(self, diff_text: str, *, idea: str = "", source: str = "external") -> Implementation:
        """Fig. 4.2 (right) ``value(code_diff)``: package a given diff without the LLM (validated and dry-run)."""
        iid = make_idea_id(
            self.env.spec.name, f"{idea}\0diff\0{hashlib.sha256(diff_text.encode()).hexdigest()}"
        )
        prior = self.existing(iid, idea)
        if prior is not None:
            return prior
        check = self.check(diff_text)
        attempt = {
            "sample_index": 0,
            "revision": 0,
            "tag": "direct",
            "ok": check.ok,
            "stage": check.stage,
            "log": check.log,
            "diff": check.diff_text,
        }
        samples = [{"sample_index": 0, "ok": check.ok, "attempts": [attempt]}]
        executor = self._executor_meta(source) | {"model": None}
        if check.ok and check.parsed is not None:
            return self._publish(iid, idea, check.parsed, 0, samples, executor)
        meta = {
            "idea_id": iid,
            "idea": idea,
            "env": self._env_meta(),
            "executor": executor,
            "samples": samples,
            "n_samples": 1,
            "max_revisions": 0,
            "created": now(),
        }
        record = build_record(meta, None, status=Status.IMPLEMENTATION_FAILED.value, reason=check.log[-2000:])
        write_json(self.storage, result_path(iid), record)
        return Implementation(iid, idea, False, None, None, samples, result_path=result_path(iid))


# --------------------------------------------------------------------------- distributed mode
def submit_ideas(storage: Storage, env_name: str, ideas: Sequence[str]) -> list[str]:
    """Put ideas in the ``ideas/`` inbox (what the ideator does in distributed mode); returns their ids."""
    ids = []
    for idea in ideas:
        iid = make_idea_id(env_name, idea)
        path = f"{IDEAS}/{iid}.json"
        if not storage.exists(path):
            write_json(storage, path, {"idea_id": iid, "idea": idea, "env": env_name, "submitted": now()})
        ids.append(iid)
    return ids


def inbox(storage: Storage, env_name: str) -> list[dict[str, Any]]:
    """Submitted ideas of ``env_name`` that have neither a pending codebase nor a result yet."""
    out = []
    for path in storage.list(f"{IDEAS}/"):
        if not path.endswith(".json"):
            continue
        entry = read_json(storage, path)
        iid = entry["idea_id"]
        if entry.get("env") != env_name:
            continue
        if storage.exists(pending_meta_path(iid)) or storage.exists(result_path(iid)):
            continue
        out.append(entry)
    return out


async def implement_loop(
    env: EnvDir,
    client: LLMClient,
    storage: Storage | str | Path,
    cfg: ExecutorConfig | None = None,
    *,
    poll_s: float | None = None,
    max_polls: int | None = None,
    until_idle: bool = False,
    stop: threading.Event | None = None,
) -> int:
    """Implementer service loop: poll ``ideas/`` every ``poll_s`` (default ``implementer.poll_s``), implement
    new ideas, repeat.

    Stops when ``stop`` is set, after ``max_polls`` polls, or (``until_idle``) at the first poll that finds
    nothing new. Returns the number of ideas processed (implemented or failed).
    """
    cfg = cfg or ExecutorConfig()  # the isolation policy is enforced where code runs (the worker)
    storage = storage if isinstance(storage, Storage) else get_storage(storage)
    implementer = Implementer(env, client, storage, cfg.implementer)
    interval = cfg.implementer.poll_s if poll_s is None else poll_s
    done = polls = 0
    while True:
        todo = inbox(storage, env.spec.name)
        if todo:
            await implementer.implement_many([t["idea"] for t in todo], [t["idea_id"] for t in todo])
            done += len(todo)
        polls += 1
        if (stop is not None and stop.is_set()) or (max_polls is not None and polls >= max_polls):
            break
        if until_idle and not todo:
            break
        await asyncio.sleep(interval)
    return done


__all__ = [
    "TAG_IMPLEMENT",
    "TAG_REVISE",
    "CheckResult",
    "Implementation",
    "ImplementationError",
    "Implementer",
    "implement_loop",
    "inbox",
    "submit_ideas",
    "zip_tree",
]
