"""Code diffs written by the executor LLM: extraction, parsing, validation and application (§4.2.2).

The thesis' executor produces "code diff files" that are patched into the baseline codebase; if a diff "cannot
be patched into the original codebase, we provide the patch log and ask the model to revise its generation"
(L3005–3008). The diffs shown in App. C.1.2 are standard multi-file unified diffs whose ``---``/``+++`` paths
are identical and carry no ``a/``/``b/`` prefixes (L6474–6476, L7026–7028); git-style prefixes are accepted
and stripped.

Security: a diff is validated **before** ``patch`` ever sees it. Rejected: absolute paths,
``..``, symlinks (mode 120000), binary patches, renames/copies, files outside the environment's editable globs,
anything under or named like a protected file, and changes to binary editable files. ``patch`` then receives
our canonical re-rendering of the parsed diff (never the raw LLM text) with ``--unified`` forced, so ed-script
and other non-unified inputs are impossible. After a real application the changed files are compared with the
files the diff names.
"""

from __future__ import annotations

import fnmatch
import hashlib
import itertools
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from csia.researcher.env.base import EnvDir, is_text, iter_files
from csia.researcher.sandbox.base import find_tool, host_path

DEV_NULL = "/dev/null"
#: Conservative path charset: no spaces, backslashes, colons (drive letters), quotes or control characters.
_PATH_RE = re.compile(r"^[A-Za-z0-9_.+\-/]+$")
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_FENCE_RE = re.compile(r"^```[ \t]*([A-Za-z0-9_+-]*)[ \t]*$")
_GIT_SAFE_HEADERS = ("index ", "new file mode ", "deleted file mode ", "old mode ", "new mode ")
_GIT_FORBIDDEN_HEADERS = (
    "rename from",
    "rename to",
    "copy from",
    "copy to",
    "similarity index",
    "dissimilarity index",
)
_ALLOWED_MODES = {"100644", "100755"}


class DiffError(ValueError):
    """The text is not a usable unified diff (the message is fed back to the executor LLM)."""


# --------------------------------------------------------------------------- data model
@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str  # text after the second "@@" (function context), kept verbatim
    lines: list[str]  # body lines including their ' ', '-', '+' or '\\' prefix

    def header(self) -> str:
        return f"@@ -{self.old_start},{self.old_count} +{self.new_start},{self.new_count} @@{self.section}"


@dataclass
class FilePatch:
    old_path: str | None  # None = /dev/null (file creation)
    new_path: str | None  # None = /dev/null (file deletion)
    hunks: list[Hunk] = field(default_factory=list)
    git_headers: list[str] = field(default_factory=list)
    binary: bool = False

    @property
    def path(self) -> str:
        p = self.new_path or self.old_path
        assert p is not None
        return p

    @property
    def is_new(self) -> bool:
        return self.old_path is None

    @property
    def is_deleted(self) -> bool:
        return self.new_path is None


@dataclass
class ParsedDiff:
    files: list[FilePatch]
    warnings: list[str] = field(default_factory=list)

    @property
    def paths(self) -> list[str]:
        return list(dict.fromkeys(f.path for f in self.files))

    def render(self) -> str:
        """Canonical unified diff (``-p0`` paths, consistent hunk counts): what ``patch`` receives."""
        out: list[str] = []
        for f in self.files:
            out.append(f"--- {f.old_path or DEV_NULL}")
            out.append(f"+++ {f.new_path or DEV_NULL}")
            for h in f.hunks:
                out.append(h.header())
                out.extend(h.lines)
        return "\n".join(out) + "\n" if out else ""

    def sha256(self) -> str:
        return hashlib.sha256(self.render().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- extraction
def extract_diff(text: str) -> str | None:
    """The diff in an LLM answer: the last ```diff (or ```patch) fenced block, else a bare unified diff.

    Untagged fenced blocks are used when they look like a diff. Returns ``None`` when nothing diff-like is found.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(lines):
        m = _FENCE_RE.match(lines[i].strip())
        if m is None:
            i += 1
            continue
        lang, body = m.group(1).lower(), []
        i += 1
        while i < len(lines) and lines[i].strip() != "```":
            body.append(lines[i])
            i += 1
        blocks.append((lang, body))  # an unterminated (truncated) block runs to the end of the text
        i += 1
    tagged = [b for lang, b in blocks if lang in ("diff", "patch", "udiff")]
    untagged = [b for lang, b in blocks if lang == "" and _looks_like_diff(b)]
    for candidates in (tagged, untagged):
        if candidates:
            return "\n".join(candidates[-1]).strip("\n") + "\n"
    bare = _bare_diff(lines)
    return bare


def _looks_like_diff(lines: list[str]) -> bool:
    return any(a.startswith("--- ") and b.startswith("+++ ") for a, b in itertools.pairwise(lines))


def _bare_diff(lines: list[str]) -> str | None:
    for i, line in enumerate(lines):
        starts_git = line.startswith("diff --git ")
        starts_uni = line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")
        if starts_git or starts_uni:
            return "\n".join(lines[i:]).strip("\n") + "\n"
    return None


# --------------------------------------------------------------------------- parsing
def _header_path(raw: str) -> str:
    s = raw.split("\t", 1)[0].rstrip()
    if " " in s:  # "--- train.py 2025-01-01 10:00:00" (timestamp separated by spaces)
        head, rest = s.split(" ", 1)
        if re.match(r"^\(?\d{4}-\d\d-\d\d", rest.strip()) or rest.strip().startswith("(revision"):
            s = head
    return s


def _strip_prefixes(old: str, new: str) -> tuple[str, str]:
    """git-style ``a/``/``b/`` prefixes are dropped (``-p0`` paths, as in the thesis' examples)."""
    old_ok = old == DEV_NULL or old.startswith("a/")
    new_ok = new == DEV_NULL or new.startswith("b/")
    if old_ok and new_ok and not (old == DEV_NULL and new == DEV_NULL):
        old = old if old == DEV_NULL else old[2:]
        new = new if new == DEV_NULL else new[2:]

    def dot(p: str) -> str:
        while p.startswith("./"):
            p = p[2:]
        return p

    return dot(old), dot(new)


def _is_hunk_line(line: str) -> bool:
    return line == "" or line[0] in " +-\\"


def _parse_hunk(lines: list[str], i: int, *, repair_counts: bool, warnings: list[str]) -> tuple[Hunk, int]:
    m = _HUNK_RE.match(lines[i])
    if m is None:
        raise DiffError(f"line {i + 1}: malformed hunk header {lines[i]!r} (expected '@@ -a,b +c,d @@')")
    old_start, new_start = int(m.group(1)), int(m.group(3))
    old_count = int(m.group(2)) if m.group(2) is not None else 1
    new_count = int(m.group(4)) if m.group(4) is not None else 1
    start = i
    i += 1
    body: list[str] = []
    # The body ends at the next hunk/file header, at a line that cannot belong to a hunk, or at the end.
    while i < len(lines):
        line = lines[i]
        if line.startswith("@@") or line.startswith("diff "):
            break
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            break
        if not _is_hunk_line(line):
            break
        body.append(line)
        i += 1

    def counts(b: list[str]) -> tuple[int, int]:
        o = sum(1 for x in b if x == "" or x[0] in " -")
        n = sum(1 for x in b if x == "" or x[0] in " +")
        return o, n

    # Trailing blank lines separate sections more often than they are context: drop them while the body is
    # longer than the header declares (they are then simply skipped).
    o, n = counts(body)
    while body and body[-1] == "" and (o > old_count or n > new_count):
        body.pop()
        o, n = counts(body)
    body = [" " if x == "" else x for x in body]  # an empty line inside a hunk is empty context
    if not any(x[0] in "+-" for x in body):
        raise DiffError(f"line {start + 1}: hunk {lines[start]!r} changes nothing")
    if (o, n) != (old_count, new_count):
        msg = (
            f"line {start + 1}: hunk header {lines[start]!r} declares -{old_count} +{new_count} lines "
            f"but its body has -{o} +{n}"
        )
        if not repair_counts:
            raise DiffError(msg)
        warnings.append(msg + " (counts corrected)")
        old_count, new_count = o, n
    return Hunk(old_start, old_count, new_start, new_count, m.group(5), body), i


def parse_diff(text: str, *, repair_counts: bool = True) -> ParsedDiff:
    """Parse a (multi-file) unified diff; git extended headers are kept for validation.

    ``repair_counts``: hunk bodies are delimited structurally and miscounted ``@@`` headers are corrected (with
    a warning) instead of being rejected; context matching is still left to ``patch``.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files: list[FilePatch] = []
    warnings: list[str] = []
    git_headers: list[str] = []
    git_paths: tuple[str, str] | None = None
    binary = False
    i = 0

    def flush_git_only() -> None:
        nonlocal git_headers, git_paths, binary
        if git_paths is not None:  # a "diff --git" section without ---/+++ (mode change, binary, rename…)
            old, new = _strip_prefixes(*git_paths)
            files.append(FilePatch(old, new, [], git_headers, binary))
        git_headers, git_paths, binary = [], None, False

    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            flush_git_only()
            parts = line[len("diff --git ") :].split(" ")
            git_paths = (parts[0], parts[-1]) if len(parts) >= 2 else ("", "")
            git_headers = [line]
            i += 1
            continue
        if line.startswith("GIT binary patch") or (
            line.startswith("Binary files ") and line.endswith("differ")
        ):
            binary = True
            git_headers.append(line)
            if git_paths is None:  # binary marker without a git header
                files.append(FilePatch("<binary>", "<binary>", [], [line], True))
            i += 1
            continue
        if git_paths is not None and line.startswith((*_GIT_SAFE_HEADERS, *_GIT_FORBIDDEN_HEADERS)):
            git_headers.append(line)
            i += 1
            continue
        if line.startswith("*** ") and i + 1 < len(lines) and lines[i + 1].startswith("--- "):
            raise DiffError(f"line {i + 1}: context diffs are not supported; write a unified diff")
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old, new = _strip_prefixes(_header_path(line[4:]), _header_path(lines[i + 1][4:]))
            i += 2
            hunks: list[Hunk] = []
            while i < len(lines) and lines[i].startswith("@@"):
                hunk, i = _parse_hunk(lines, i, repair_counts=repair_counts, warnings=warnings)
                hunks.append(hunk)
            if not hunks:
                raise DiffError(
                    f"file {new if new != DEV_NULL else old}: no '@@' hunk after the ---/+++ header"
                )
            files.append(
                FilePatch(
                    None if old == DEV_NULL else old,
                    None if new == DEV_NULL else new,
                    hunks,
                    git_headers,
                    binary,
                )
            )
            git_headers, git_paths, binary = [], None, False
            continue
        if line.startswith("@@"):
            raise DiffError(f"line {i + 1}: hunk header outside a file section (missing '---'/'+++' lines)")
        if git_paths is not None and line.strip():
            flush_git_only()
        i += 1  # prose, "Index:" lines and separators are ignored
    flush_git_only()
    if not files:
        raise DiffError("no unified diff found (expected '--- path', '+++ path' and '@@' hunks)")
    return ParsedDiff(files, warnings)


# --------------------------------------------------------------------------- validation
@dataclass
class DiffValidation:
    ok: bool
    errors: list[str]
    warnings: list[str] = field(default_factory=list)

    def log(self) -> str:
        lines = [f"error: {e}" for e in self.errors] + [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def check_rel_path(p: str) -> str | None:
    """Why ``p`` is not a safe relative POSIX path (``None`` if it is)."""
    if not p:
        return "empty path"
    if p.startswith("/") or p.startswith("~") or re.match(r"^[A-Za-z]:", p) or p.startswith("\\\\"):
        return f"{p!r} is an absolute path"
    if "\\" in p:
        return f"{p!r} contains a backslash (use '/' separators)"
    parts = p.split("/")
    if ".." in parts:
        return f"{p!r} contains '..'"
    if any(part in ("", ".") for part in parts):
        return f"{p!r} has an empty or '.' path component"
    if not _PATH_RE.match(p):
        return f"{p!r} contains characters outside [A-Za-z0-9_.+-/]"
    if len(p) > 255:
        return f"{p!r} is too long"
    return None


def protected_names(env: EnvDir) -> tuple[set[str], set[str], list[str]]:
    """(protected relative paths, protected basenames, protected glob patterns), all case-folded."""
    rels = {r.casefold() for r in iter_files(env.protected_dir)} if env.protected_dir.is_dir() else set()
    rels |= {p.casefold() for p in env.spec.protected if not any(c in p for c in "*?[")}
    bases = {PurePosixPath(r).name for r in rels}
    patterns = [p.casefold() for p in env.spec.protected]
    return rels, bases, patterns


def is_protected(path: str, env: EnvDir) -> bool:
    """Under ``protected/``, equal to or named like a protected file, or matching a protected pattern."""
    cf = path.casefold()
    rels, bases, patterns = protected_names(env)
    if cf.split("/")[0] == "protected" or cf in rels or PurePosixPath(cf).name in bases:
        return True
    return any(fnmatch.fnmatchcase(cf, pat) for pat in patterns)


def validate_diff(
    diff: ParsedDiff | str,
    env: EnvDir,
    *,
    baseline_dir: Path | None = None,
    max_files: int = 64,
    max_bytes: int = 1_000_000,
) -> DiffValidation:
    """Check a diff against the environment's editable/protected lists and the baseline tree."""
    if isinstance(diff, str):
        try:
            diff = parse_diff(diff)
        except DiffError as exc:
            return DiffValidation(False, [str(exc)])
    base = baseline_dir if baseline_dir is not None else env.editable_dir
    errors: list[str] = []
    rendered = diff.render()
    if len(rendered.encode("utf-8")) > max_bytes:
        errors.append(f"the diff is larger than {max_bytes} bytes")
    if len(diff.files) > max_files:
        errors.append(f"the diff touches {len(diff.files)} files (at most {max_files})")
    editable = ", ".join(env.spec.editable)
    for f in diff.files:
        label = f.new_path or f.old_path or "?"
        for h in f.git_headers:
            if h.startswith(_GIT_FORBIDDEN_HEADERS):
                errors.append(f"{label}: renames and copies are not allowed ({h.strip()!r})")
            elif h.startswith(("new file mode ", "deleted file mode ", "old mode ", "new mode ")):
                mode = h.rsplit(" ", 1)[-1]
                if mode == "120000":
                    errors.append(f"{label}: symbolic links are not allowed")
                elif mode not in _ALLOWED_MODES:
                    errors.append(f"{label}: unsupported file mode {mode}")
        if f.binary:
            errors.append(f"{label}: binary patches are not allowed")
            continue
        if not f.hunks:
            errors.append(f"{label}: no textual change (mode-only or empty file sections are not allowed)")
        if f.old_path is None and f.new_path is None:
            errors.append("a file section has /dev/null as both paths")
            continue
        if f.old_path is not None and f.new_path is not None and f.old_path != f.new_path:
            errors.append(f"{f.old_path} -> {f.new_path}: renames are not allowed (use the same path twice)")
        for p in dict.fromkeys(q for q in (f.old_path, f.new_path) if q is not None):
            why = check_rel_path(p)
            if why is not None:
                errors.append(why)
                continue
            if is_protected(p, env):
                errors.append(f"{p} is protected (evaluation code or data) and cannot be created or modified")
                continue
            if not env.is_editable(p):
                errors.append(f"{p} is not an editable file (editable patterns: {editable})")
                continue
            target = base / p
            cur = base
            for part in PurePosixPath(p).parts[:-1]:
                cur = cur / part
                if cur.is_symlink():
                    errors.append(f"{p}: path goes through a symbolic link")
                    break
                if cur.exists() and not cur.is_dir():
                    errors.append(f"{p}: {cur.relative_to(base).as_posix()} is a file, not a directory")
                    break
            if target.is_symlink():
                errors.append(f"{p} is a symbolic link")
            elif target.is_dir():
                errors.append(f"{p} is a directory")
            elif target.exists():
                if not is_text(target.read_bytes()):
                    errors.append(f"{p} is a binary file and cannot be modified or deleted")
                elif f.is_new:
                    errors.append(f"{p} already exists: modify it instead of creating it from /dev/null")
            elif not f.is_new:
                errors.append(f"{p} does not exist in the codebase (create new files from /dev/null)")
    return DiffValidation(not errors, errors, list(diff.warnings))


# --------------------------------------------------------------------------- application
@dataclass
class PatchResult:
    ok: bool
    log: str
    returncode: int | None
    dry_run: bool
    changed: list[str] = field(default_factory=list)


def _patch_env(patch_exe: str) -> dict[str, str]:
    env = {"PATH": str(Path(patch_exe).parent), "LANG": "C", "LC_ALL": "C"}
    for k in ("SYSTEMROOT", "WINDIR", "TMP", "TEMP"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def _run_patch(
    code_dir: Path, text: str, *, dry_run: bool, patch_exe: str, timeout_s: float
) -> tuple[int | None, str]:
    argv = [
        patch_exe,
        "-p0",
        "--batch",
        "--forward",
        "--no-backup-if-mismatch",
        "--unified",
        "--reject-file=-",
    ]
    if dry_run:
        argv.append("--dry-run")
    shown = "patch " + " ".join(argv[1:])
    try:
        r = subprocess.run(
            argv,
            cwd=code_dir,
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=timeout_s,
            env=_patch_env(patch_exe),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"$ {shown}\npatch timed out after {timeout_s:.0f} s"
    out = (r.stdout + r.stderr).decode("utf-8", errors="replace").strip()
    return r.returncode, f"$ {shown}\n{out}\nexit status {r.returncode}"


def apply_diff(
    code_dir: Path,
    diff: ParsedDiff | str,
    *,
    dry_run: bool = False,
    patch_bin: str | None = None,
    timeout_s: float = 60.0,
) -> PatchResult:
    """Apply a validated diff with GNU patch (``-p0 --batch --forward --no-backup-if-mismatch``).

    ``patch --dry-run`` always runs first; with ``dry_run=False`` the real application follows only if the
    dry run succeeded, and the files that changed are checked against the files the diff names.
    """
    if isinstance(diff, str):
        try:
            diff = parse_diff(diff)
        except DiffError as exc:
            return PatchResult(False, f"error: {exc}", None, dry_run)
    patch_exe = find_tool("patch", patch_bin)
    text = diff.render()
    rc, log = _run_patch(code_dir, text, dry_run=True, patch_exe=patch_exe, timeout_s=timeout_s)
    if rc != 0 or dry_run:
        return PatchResult(rc == 0, log, rc, True, diff.paths if rc == 0 else [])
    before = {rel: hashlib.sha256((code_dir / rel).read_bytes()).hexdigest() for rel in iter_files(code_dir)}
    rc, real_log = _run_patch(code_dir, text, dry_run=False, patch_exe=patch_exe, timeout_s=timeout_s)
    log = f"{log}\n{real_log}"
    if rc != 0:
        return PatchResult(False, log, rc, False)
    after = {rel: hashlib.sha256((code_dir / rel).read_bytes()).hexdigest() for rel in iter_files(code_dir)}
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    unexpected = [c for c in changed if c not in set(diff.paths)]
    if unexpected:
        return PatchResult(
            False, f"{log}\nerror: patch changed files the diff does not name: {unexpected}", rc, False
        )
    return PatchResult(True, log, rc, False, changed)


def dry_run_on_copy(
    baseline_dir: Path, diff: ParsedDiff, *, patch_bin: str | None = None, timeout_s: float = 60.0
) -> PatchResult:
    """``patch --dry-run`` on a fresh copy of the files the diff touches (the baseline is never modified)."""
    with tempfile.TemporaryDirectory(prefix="csia-dry-") as tmp:
        root = Path(tmp)
        for p in diff.paths:
            src = baseline_dir / p
            if src.is_file():
                dst = root / p
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        result = apply_diff(root, diff, dry_run=True, patch_bin=patch_bin, timeout_s=timeout_s)
        result.log = result.log.replace(host_path(root), "<codebase>")
        return result


__all__ = [
    "DEV_NULL",
    "DiffError",
    "DiffValidation",
    "FilePatch",
    "Hunk",
    "ParsedDiff",
    "PatchResult",
    "apply_diff",
    "check_rel_path",
    "dry_run_on_copy",
    "extract_diff",
    "is_protected",
    "parse_diff",
    "validate_diff",
]
