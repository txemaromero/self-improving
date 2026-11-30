"""Sandbox interface for executing LLM-generated code (docs/SECURITY.md).

Every candidate program (the patched ``run.sh`` and everything it starts) and every protected evaluation runs
through :meth:`Sandbox.run`. The thesis does not describe the isolation of its execution environment; it only
says that the environment cannot install packages (L6012–6014, DECISIONS D-RES-11). The isolation policy is
ours and lives in docs/SECURITY.md:

* :class:`~csia.researcher.sandbox.docker.DockerSandbox` and
  :class:`~csia.researcher.sandbox.apptainer.ApptainerSandbox` are the real isolation for LLM-generated code;
* :class:`~csia.researcher.sandbox.subprocess_sandbox.SubprocessSandbox` (``smoke`` and tests) only scrubs the
  environment, limits resources and blocks Python sockets. It is **not** strong isolation.

Paths: a :class:`Mount` names a host directory (``source``) and where the command sees it (``target``). Container
sandboxes bind it at ``target``; the subprocess sandbox cannot relocate directories, so the command sees
``source`` itself. :meth:`Sandbox.guest_path` returns the path the command must be given.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
import shutil
import stat
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.researcher.env.base import ResourceSpec

IS_WINDOWS = sys.platform == "win32"

#: Environment variable names that may carry credentials. Sandboxes start from an empty environment, so
#: inherited variables never reach the candidate; this pattern additionally rejects such names when a caller
#: tries to pass them explicitly (no credentials are mounted).
SECRET_ENV_RE = re.compile(
    r"(_API_KEY|_APIKEY|_TOKEN|_SECRET|_SECRET_KEY|_PASSWORD|_PASSWD|_CREDENTIALS?|_ACCESS_KEY|_PRIVATE_KEY)$"
    r"|^(AWS_|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_|ANTHROPIC_|OPENAI_|GOOGLE_|GCLOUD_|AZURE_|GITHUB_|GH_"
    r"|WANDB_API_KEY|SSH_AUTH_SOCK|KUBECONFIG|DOCKER_|NETRC|PIP_INDEX_URL|PIP_EXTRA_INDEX_URL|UV_INDEX)",
    re.IGNORECASE,
)

#: Proxy address that nothing listens on (port 9 = "discard"): well-behaved HTTP clients fail fast.
UNREACHABLE_PROXY = "http://127.0.0.1:9"


class SandboxError(RuntimeError):
    """The sandbox could not be set up (a configuration or host problem, never a candidate failure)."""


# --------------------------------------------------------------------------- data types
@dataclass(frozen=True)
class Mount:
    """A host directory made available to the command (read-only by default)."""

    source: Path
    target: str
    read_only: bool = True
    # subprocess sandbox only: strip write permission from the source. The worker's protected copies use it;
    # environment data directories (the user's originals) do not, so their permissions are never changed.
    protect_source: bool = True


@dataclass(frozen=True)
class Limits:
    """Hard limits of one execution. Built from the environment's :class:`ResourceSpec`."""

    wall_time_s: float
    cpu_time_s: float | None = None
    memory_bytes: int | None = None
    max_procs: int | None = None
    file_size_bytes: int | None = None
    network: bool = False
    cpus: float = 1.0
    gpus: int = 0

    @classmethod
    def from_resources(
        cls,
        resources: ResourceSpec,
        *,
        phase: Literal["run", "eval"] = "run",
        max_procs: int | None = 256,
    ) -> Limits:
        """``run`` gets ``time_limit_s``, ``eval`` gets ``eval_time_limit_s`` (both hard wall-clock limits).

        CPU time is capped at wall time × cpus (our choice: a run cannot legitimately use more), memory at
        ``memory_gb`` and the size of any single written file at ``disk_gb``.
        """
        wall = float(resources.time_limit_s if phase == "run" else resources.eval_time_limit_s)
        return cls(
            wall_time_s=wall,
            cpu_time_s=wall * max(1, resources.cpus),
            memory_bytes=int(resources.memory_gb * 2**30),
            max_procs=max_procs,
            file_size_bytes=int(resources.disk_gb * 2**30),
            network=resources.network,
            cpus=float(resources.cpus),
            gpus=resources.gpus,
        )


@dataclass
class ExecResult:
    """Outcome of :meth:`Sandbox.run`. Full logs are files; the tails are kept for records and prompts."""

    command: str
    argv: list[str]
    returncode: int | None
    stdout_tail: str
    stderr_tail: str
    stdout_path: Path
    stderr_path: Path
    duration_s: float
    timed_out: bool = False
    killed_reason: str | None = None  # "wall_time" | "cpu_time" | "file_size" | "memory" | None
    sandbox: str = ""
    isolation: list[str] = field(default_factory=list)  # mechanisms that were active
    peak_memory_bytes: int | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and self.killed_reason is None

    def to_json(self, *, paths: Mapping[str, str] | None = None) -> dict[str, Any]:
        """JSON view; ``paths`` may replace the local log paths by storage paths."""
        return {
            "command": self.command,
            "argv": self.argv,
            "returncode": self.returncode,
            "ok": self.ok,
            "timed_out": self.timed_out,
            "killed_reason": self.killed_reason,
            "duration_s": round(self.duration_s, 3),
            "sandbox": self.sandbox,
            "isolation": self.isolation,
            "peak_memory_bytes": self.peak_memory_bytes,
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "stdout_log": (paths or {}).get("stdout", str(self.stdout_path)),
            "stderr_log": (paths or {}).get("stderr", str(self.stderr_path)),
        }


class Sandbox(ABC):
    """Runs one shell command (``bash -c``) under :class:`Limits` with the given mounts."""

    kind: str = "abstract"
    #: Interpreter the candidate gets as ``$PYTHON``.
    python: str = "python"

    def guest_path(self, mount: Mount) -> str:
        """Path at which the command sees ``mount`` (container sandboxes: ``mount.target``)."""
        return mount.target

    @abstractmethod
    def run(
        self,
        command: str,
        *,
        workdir: Path,
        env: Mapping[str, str] | None = None,
        limits: Limits,
        mounts: Sequence[Mount] = (),
        log_dir: Path | None = None,
        name: str = "exec",
    ) -> ExecResult:
        """Execute ``command`` with ``bash -c`` in ``workdir`` and wait for it (never longer than the limit)."""


# --------------------------------------------------------------------------- configuration
class SandboxConfig(StrictModel):
    """Which sandbox runs candidate code, and its knobs (docs/SECURITY.md)."""

    kind: Literal["subprocess", "docker", "apptainer"] = "subprocess"
    image: str | None = None  # container image; None = the environment's ``image`` (resources.yaml)
    bash_path: str | None = None  # subprocess: bash to use (Windows: Git Bash; never WSL's System32\bash.exe)
    python: str | None = None  # $PYTHON for the candidate; None = this interpreter / "python" in containers
    gpus: str | None = None  # docker ``--gpus`` value ("all", "device=0,1"); None = from the resources
    extra_args: list[str] = Field(default_factory=list)  # appended to docker run / apptainer exec
    max_procs: int = Field(default=256, gt=0)
    tail_chars: int = Field(default=4000, gt=0)
    scratch_dir: str | None = None  # subprocess: where per-run HOME/TMP are created (default: system temp)
    keep_scratch: bool = False
    # The subprocess sandbox is weak isolation: refuse to run code from a real (non-mock) LLM with it unless
    # this is set explicitly (docs/SECURITY.md: LLM-generated code never runs outside a sandbox).
    allow_weak_isolation: bool = False
    posix_unshare: bool = True  # subprocess on Linux: try an unprivileged network namespace (unshare --net)
    # Docker
    docker_bin: str = "docker"
    user: str = "65534:65534"  # nobody:nogroup
    network_name: str | None = None  # docker network used ONLY when the environment needs network (allowlist)
    tmpfs_size: str = "1g"
    pull: Literal["never", "missing", "always"] = "never"  # images are pinned and pre-pulled
    startup_grace_s: float = Field(default=30.0, ge=0)
    # Apptainer
    apptainer_bin: str = "apptainer"
    apptainer_cgroups: bool = False  # --memory/--cpus/--pids-limit need cgroups v2 delegation


# --------------------------------------------------------------------------- host tools
_WINDOWS_STUB_DIRS = ("system32", "sysnative", "windowsapps")


def _is_windows_stub(path: str) -> bool:
    """``C:\\Windows\\System32\\bash.exe`` is the WSL launcher, not a POSIX shell for Windows paths."""
    parts = [p.casefold() for p in Path(path).parts]
    return any(d in parts for d in _WINDOWS_STUB_DIRS)


def _git_tool_candidates(exe: str) -> list[Path]:
    roots: list[Path] = []
    git = shutil.which("git")
    if git:
        gp = Path(git).resolve()
        roots += [gp.parent.parent, gp.parent.parent.parent]  # <Git>/cmd/git.exe, <Git>/mingw64/bin/git.exe
    if os.environ.get("LOCALAPPDATA"):
        roots.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Git")
    for var in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(var):
            roots.append(Path(os.environ[var]) / "Git")
    out: list[Path] = []
    for r in roots:
        out += [r / "usr" / "bin" / exe, r / "bin" / exe]
    return out


@functools.lru_cache(maxsize=32)
def find_tool(name: str, explicit: str | None = None) -> str:
    """Locate ``bash`` or ``patch``: explicit path, ``$CSIA_<NAME>``, PATH (skipping WSL stubs), Git for Windows."""
    if explicit:
        if Path(explicit).is_file():
            return str(Path(explicit))
        raise SandboxError(f"{name} not found at {explicit!r}")
    override = os.environ.get(f"CSIA_{name.upper()}")
    if override:
        if Path(override).is_file():
            return override
        raise SandboxError(f"CSIA_{name.upper()}={override!r} does not exist")
    found = shutil.which(name)
    if found and not (IS_WINDOWS and _is_windows_stub(found)):
        return found
    if IS_WINDOWS:
        for cand in _git_tool_candidates(f"{name}.exe"):
            if cand.is_file():
                return str(cand)
    raise SandboxError(
        f"{name} not found (Windows: install Git for Windows; or set CSIA_{name.upper()} / sandbox.bash_path)"
    )


def find_bash(explicit: str | None = None) -> str:
    return find_tool("bash", explicit)


def host_path(p: Path | str) -> str:
    """Absolute path in a form both bash (MSYS on Windows) and Python accept (forward slashes)."""
    return Path(p).resolve().as_posix()


def interpreter_path(p: Path | str) -> str:
    """Like :func:`host_path` but without resolving symlinks: a virtualenv's ``bin/python`` is a symlink to
    the base interpreter, and Python only finds the venv's ``pyvenv.cfg`` (hence its site-packages) through
    the unresolved path."""
    return Path(p).absolute().as_posix()


# --------------------------------------------------------------------------- helpers
def check_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """Validate variables a caller passes to a sandboxed command: no credential-like names."""
    out: dict[str, str] = {}
    for k, v in (env or {}).items():
        if SECRET_ENV_RE.search(k):
            raise ValueError(f"refusing to pass {k!r} into a sandbox (credential-like variable name)")
        if "\0" in k or "=" in k or "\0" in str(v):
            raise ValueError(f"invalid environment variable {k!r}")
        out[k] = str(v)
    return out


def sandbox_base_env(limits: Limits, *, home: str, tmp: str, python: str) -> dict[str, str]:
    """Variables every sandbox sets: no credentials, offline libraries, bounded thread pools."""
    threads = str(max(1, int(limits.cpus)))
    env = {
        "HOME": home,
        "TMPDIR": tmp,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHON": python,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "NUMEXPR_NUM_THREADS": threads,
        # Offline mode for the libraries a candidate is likely to use (they are flags, not credentials).
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "UV_OFFLINE": "1",
    }
    if not limits.network:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY"):
            env[k] = UNREACHABLE_PROXY
            env[k.lower()] = UNREACHABLE_PROXY
        env["NO_PROXY"] = env["no_proxy"] = ""
    return env


def read_tail(path: Path, max_chars: int) -> str:
    """Last ``max_chars`` characters of a (possibly huge) log file."""
    try:
        size = path.stat().st_size
    except OSError:
        return ""
    with path.open("rb") as fh:
        if size > 4 * max_chars:
            fh.seek(size - 4 * max_chars)
        data = fh.read()
    return data.decode("utf-8", errors="replace")[-max_chars:]


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:64] or "exec"


def make_read_only(root: Path) -> None:
    """Remove write permission recursively (best effort; on Windows only files get the read-only attribute)."""
    if not root.exists():
        return
    paths = [root] if root.is_file() else [*root.rglob("*"), root]
    for p in sorted(paths, key=lambda q: len(q.parts), reverse=True):  # children before parents
        if p.is_symlink():
            continue
        mode = p.stat().st_mode
        p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def make_writable(root: Path, *, everyone: bool = False) -> None:
    """Restore write permission recursively (``everyone``: also for group/other, for container users)."""
    if not root.exists():
        return
    extra = stat.S_IWGRP | stat.S_IWOTH | stat.S_IRGRP | stat.S_IROTH if everyone else 0
    for p in [root, *root.rglob("*")] if root.is_dir() else [root]:
        if p.is_symlink():
            continue
        mode = p.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR | extra
        if p.is_dir():
            mode |= stat.S_IXUSR | ((stat.S_IXGRP | stat.S_IXOTH) if everyone else 0)
        p.chmod(mode)


def _rmtree_onerror(func: Callable[..., Any], path: str, _exc: object) -> None:
    Path(path).chmod(stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    func(path)


def rmtree_force(path: Path) -> None:
    """``shutil.rmtree`` that also removes read-only trees (both platforms) and ignores a missing tree."""
    if not path.exists():
        return
    with contextlib.suppress(OSError):  # best effort; rmtree's handler retries per file
        make_writable(path)
    shutil.rmtree(path, onerror=_rmtree_onerror)


def copy_tree_read_only(src: Path, dst: Path) -> None:
    """Copy ``src`` to a fresh ``dst`` (no symlinks, no caches) and make the copy read-only."""
    if dst.exists():
        rmtree_force(dst)
    shutil.copytree(src, dst, symlinks=False, ignore=shutil.ignore_patterns("__pycache__"))  # = iter_files
    make_read_only(dst)


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def bind_source(p: Path) -> str:
    """Absolute host path for a bind mount; ':' and ',' (except a Windows drive) would break the syntax."""
    s = str(p.resolve())
    rest = s[2:] if _DRIVE_RE.match(s) else s
    if ":" in rest or "," in rest:
        raise SandboxError(f"mount source {s!r} contains ':' or ',' and cannot be bind-mounted safely")
    return s


def check_guest_target(target: str) -> str:
    p = PurePosixPath(target)
    if not p.is_absolute() or ".." in p.parts or ":" in target or "," in target:
        raise SandboxError(f"invalid mount target {target!r} (absolute POSIX path without '..', ':' or ',')")
    return str(p)


__all__ = [
    "IS_WINDOWS",
    "SECRET_ENV_RE",
    "UNREACHABLE_PROXY",
    "ExecResult",
    "Limits",
    "Mount",
    "Sandbox",
    "SandboxConfig",
    "SandboxError",
    "bind_source",
    "check_env",
    "check_guest_target",
    "copy_tree_read_only",
    "find_bash",
    "find_tool",
    "host_path",
    "is_within",
    "make_read_only",
    "make_writable",
    "read_tail",
    "rmtree_force",
    "safe_name",
    "sandbox_base_env",
]
