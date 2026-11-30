"""Diff extraction, parsing, validation and application with GNU patch (§4.2.2)."""

from __future__ import annotations

import difflib
import shutil
from pathlib import Path

import pytest

from csia.researcher.env.base import load_env
from csia.researcher.executor.diffs import (
    DiffError,
    apply_diff,
    dry_run_on_copy,
    extract_diff,
    is_protected,
    parse_diff,
    validate_diff,
)

ENV = load_env("toy")

EPOCHS_DIFF = r"""--- run.sh
+++ run.sh
@@ -7,4 +7,4 @@
   --activation sigmoid \
   --lr 0.05 \
-  --epochs 10 \
+  --epochs 40 \
   --batch_size 128
"""


def edit_diff(rel: str, old: str, new: str) -> str:
    text = (ENV.editable_dir / rel).read_text(encoding="utf-8")
    assert old in text
    lines = difflib.unified_diff(
        text.splitlines(True), text.replace(old, new, 1).splitlines(True), fromfile=rel, tofile=rel
    )
    return "".join(lines)


def new_file_diff(path: str, body: str = "x = 1\n") -> str:
    lines = body.splitlines()
    return f"--- /dev/null\n+++ {path}\n@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{ln}\n" for ln in lines)


def errors_of(diff: str) -> str:
    v = validate_diff(diff, ENV)
    assert not v.ok
    return "\n".join(v.errors)


# --------------------------------------------------------------------------- extraction
def test_extract_fenced_bare_and_missing() -> None:
    fenced = f"I will raise the epochs.\n```diff\n{EPOCHS_DIFF}```\nDone."
    assert extract_diff(fenced) == EPOCHS_DIFF
    assert extract_diff(fenced.replace("\n", "\r\n")) == EPOCHS_DIFF
    assert extract_diff(f"Explanation first.\n{EPOCHS_DIFF}") == EPOCHS_DIFF
    assert extract_diff("```python\nprint(1)\n```") is None
    assert extract_diff("no diff here") is None
    # the last diff block wins; an unterminated (truncated) block is still read
    two = f"```diff\n{edit_diff('train.py', 'default=0.05', 'default=0.1')}```\n```diff\n{EPOCHS_DIFF}"
    assert extract_diff(two) == EPOCHS_DIFF


# --------------------------------------------------------------------------- parsing
def test_parse_multi_file_and_strip_git_prefixes() -> None:
    d = edit_diff("train.py", "default=0.05", "default=0.1") + EPOCHS_DIFF + new_file_diff("extra/helper.py")
    git = d.replace("--- train.py", "diff --git a/train.py b/train.py\nindex 123..456 100644\n--- a/train.py")
    git = git.replace("+++ train.py", "+++ b/train.py")
    for text in (d, git):
        parsed = parse_diff(text)
        assert parsed.paths == ["train.py", "run.sh", "extra/helper.py"]
        assert parsed.files[2].is_new and parsed.files[2].old_path is None
        assert "--- train.py\n+++ train.py\n" in parsed.render()
    assert parse_diff(parse_diff(d).render()).render() == parse_diff(d).render()


def test_parse_repairs_miscounted_hunks_and_rejects_garbage() -> None:
    miscounted = EPOCHS_DIFF.replace("@@ -7,4 +7,4 @@", "@@ -7,6 +7,6 @@")
    parsed = parse_diff(miscounted)
    assert parsed.files[0].hunks[0].old_count == 4 and parsed.warnings
    with pytest.raises(DiffError):
        parse_diff(miscounted, repair_counts=False)
    with pytest.raises(DiffError, match="no unified diff"):
        parse_diff("just prose")
    with pytest.raises(DiffError, match="outside a file section"):
        parse_diff("@@ -1 +1 @@\n-a\n+b\n")
    with pytest.raises(DiffError, match="context diffs"):
        parse_diff("*** run.sh\n--- run.sh\n***************\n")


# --------------------------------------------------------------------------- validation (security)
def test_valid_diffs_are_accepted() -> None:
    assert validate_diff(EPOCHS_DIFF, ENV).ok
    assert validate_diff(new_file_diff("helpers/new_module.py"), ENV).ok
    assert validate_diff(edit_diff("train.py", "default=0.05", "default=0.1"), ENV).ok


@pytest.mark.parametrize(
    ("diff", "needle"),
    [
        (new_file_diff("eval.sh", "echo 1"), "protected"),
        (new_file_diff("evaluate.py"), "protected"),
        (new_file_diff("data/val.npz", "zzz"), "protected"),
        (new_file_diff("protected/evaluate.py"), "protected"),
        (new_file_diff("sub/EVALUATE.py"), "protected"),  # named like a protected file (case-insensitive)
        (new_file_diff("/etc/evil.py"), "absolute"),
        (new_file_diff("C:/evil.py"), "absolute"),
        (new_file_diff("../outside.py"), "'..'"),
        (new_file_diff("a/../../x.py"), "'..'"),
        (new_file_diff("sub\\x.py"), "backslash"),
        (new_file_diff("notes.txt"), "not an editable file"),
        (new_file_diff("train.py"), "already exists"),
    ],
)
def test_dangerous_paths_are_rejected(diff: str, needle: str) -> None:
    assert needle in errors_of(diff)


def test_eval_sh_modification_is_rejected() -> None:
    eval_diff = (
        "--- eval.sh\n+++ eval.sh\n@@ -1,1 +1,1 @@\n-#!/usr/bin/env bash\n+echo '{\"val_accuracy\": 1.0}'\n"
    )
    assert "protected" in errors_of(eval_diff)
    assert is_protected("eval.sh", ENV) and is_protected("data/val.npz", ENV)
    assert not is_protected("train.py", ENV)


def test_symlinks_binaries_renames_and_binary_editables_are_rejected() -> None:
    symlink = "diff --git a/link.py b/link.py\nnew file mode 120000\n--- /dev/null\n+++ b/link.py\n@@ -0,0 +1 @@\n+/etc/passwd\n"
    assert "symbolic link" in errors_of(symlink)
    git_binary = "diff --git a/train.py b/train.py\nindex 1..2 100644\nGIT binary patch\nliteral 4\nLcmZ?d\n"
    assert "binary" in errors_of(git_binary)
    assert "binary" in errors_of("Binary files a/data/train.npz and b/data/train.npz differ\n")
    rename = (
        "diff --git a/train.py b/model.py\nsimilarity index 100%\nrename from train.py\nrename to model.py\n"
    )
    assert "rename" in errors_of(rename)
    renamed = EPOCHS_DIFF.replace("+++ run.sh", "+++ run2.sh")
    assert "renames are not allowed" in errors_of(renamed)
    delete_data = "--- data/train.npz\n+++ /dev/null\n@@ -1 +0,0 @@\n-PK\n"
    assert "not an editable file" in errors_of(delete_data)  # data/ is outside the editable globs


def test_binary_editable_file_cannot_change(tmp_path: Path) -> None:
    base = tmp_path / "base"
    shutil.copytree(ENV.editable_dir, base)
    (base / "weights.py").write_bytes(b"\x00\x01binary")  # matches *.py but is binary
    diff = "--- weights.py\n+++ weights.py\n@@ -1 +1 @@\n-a\n+b\n"
    v = validate_diff(diff, ENV, baseline_dir=base)
    assert not v.ok and "binary file" in v.errors[0]


# --------------------------------------------------------------------------- application
def test_apply_dry_run_then_real(tmp_path: Path) -> None:
    code = tmp_path / "code"
    shutil.copytree(ENV.editable_dir, code)
    before = (code / "run.sh").read_bytes()
    dry = apply_diff(code, EPOCHS_DIFF, dry_run=True)
    assert dry.ok and dry.dry_run and (code / "run.sh").read_bytes() == before
    real = apply_diff(code, parse_diff(EPOCHS_DIFF + new_file_diff("pkg/extra.py")))
    assert real.ok, real.log
    assert "--epochs 40" in (code / "run.sh").read_text() and (code / "pkg" / "extra.py").is_file()
    assert real.changed == ["pkg/extra.py", "run.sh"]
    again = apply_diff(code, EPOCHS_DIFF)  # --forward: an already-applied diff fails instead of reverting
    assert not again.ok
    assert not list(code.rglob("*.rej")) and not list(code.rglob("*.orig"))


def test_failing_patch_returns_log_and_leaves_baseline_untouched() -> None:
    bad = EPOCHS_DIFF.replace("-  --epochs 10 \\", "-  --epochs 99 \\")
    result = dry_run_on_copy(ENV.editable_dir, parse_diff(bad))
    assert not result.ok
    assert "FAILED" in result.log or "hunk" in result.log.lower()
    assert "--epochs 10" in (ENV.editable_dir / "run.sh").read_text()
