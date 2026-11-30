"""Subprocess sandbox for ``smoke`` runs and tests. **It is NOT strong isolation** (docs/SECURITY.md).

What it does:

* starts the command (``bash -c``) from an **empty environment**: a minimal ``PATH`` (bash and the interpreter),
  ``HOME``/``TMP`` inside a fresh per-run scratch directory, offline flags, unreachable proxies and no inherited
  variable at all, hence no ``*_API_KEY``, ``*_TOKEN``, ``AWS_*`` or ``HF_*`` credentials;
* blocks Python networking by putting a ``sitecustomize.py`` first on ``PYTHONPATH`` that makes connections and
  DNS lookups to non-loopback addresses raise; on Linux it also tries an unprivileged network namespace
  (``unshare --user --map-current-user --net``), which blocks every process, not only Python;
* enforces limits: POSIX ``setrlimit`` (CPU time, address space, file size, processes, no core dumps) in
  ``preexec_fn`` plus a new session killed with ``killpg``; Windows a Job Object (job memory, CPU time, active
  processes, kill-on-close) created through ``ctypes``; on timeout the whole process tree is killed (Job
  Object / process group, plus a ``psutil`` sweep of the descendants);
* "mounts" are host directories: read-only ones must lie outside the working directory and lose their write
  permission. The worker passes copies (protected files), never originals.

What it does NOT do: filesystem isolation (the candidate runs as the current user and can read and write
whatever that user can), syscall filtering, network blocking for non-Python programs when no network namespace
is available (always the case on Windows), or protection against code that deliberately bypasses the Python
guard (``import _socket``, ``python -I``) or clears read-only attributes. Use Docker or Apptainer for code from
real LLMs; :class:`csia.researcher.executor.service.Executor` refuses otherwise unless
``sandbox.allow_weak_isolation`` is set.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from csia.researcher.sandbox.base import (
    ExecResult,
    Limits,
    Mount,
    Sandbox,
    SandboxError,
    check_env,
    find_bash,
    host_path,
    interpreter_path,
    is_within,
    make_read_only,
    read_tail,
    rmtree_force,
    safe_name,
    sandbox_base_env,
)

log = logging.getLogger(__name__)

try:  # psutil comes with accelerate (base install); without it only the Job Object / process group is used
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None

NETWORK_BLOCKED_MESSAGE = "csia sandbox: network access is disabled"

SITECUSTOMIZE = '''"""Network guard installed by csia's SubprocessSandbox (not strong isolation; see docs/SECURITY.md)."""
import ipaddress as _ipaddress
import socket as _socket

_MESSAGE = "__CSIA_NETWORK_MESSAGE__"


class SandboxNetworkError(PermissionError):
    pass


def _is_local(host):
    if host is None:
        return True
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    host = str(host).strip("[]").split("%")[0]
    if host in ("", "localhost", "localhost.localdomain", "ip6-localhost"):
        return True
    try:
        return _ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check(address):
    if isinstance(address, tuple) and address and not _is_local(address[0]):
        raise SandboxNetworkError(f"{_MESSAGE} (connection to {address[0]!r})")


def _guard_method(name):
    original = getattr(_socket.socket, name)

    def guarded(self, address, *args, **kwargs):
        _check(address)
        return original(self, address, *args, **kwargs)

    guarded.__name__ = name
    setattr(_socket.socket, name, guarded)


for _name in ("connect", "connect_ex"):
    _guard_method(_name)

_original_sendto = _socket.socket.sendto


def _sendto(self, data, *args):
    if args:
        _check(args[-1])
    return _original_sendto(self, data, *args)


_socket.socket.sendto = _sendto

if hasattr(_socket.socket, "sendmsg"):
    _original_sendmsg = _socket.socket.sendmsg

    def _sendmsg(self, buffers, *args):
        if len(args) >= 3:
            _check(args[2])
        return _original_sendmsg(self, buffers, *args)

    _socket.socket.sendmsg = _sendmsg


def _guard_lookup(name):
    original = getattr(_socket, name)

    def guarded(host, *args, **kwargs):
        if not _is_local(host):
            raise _socket.gaierror(_socket.EAI_NONAME, f"{_MESSAGE} (lookup of {host!r})")
        return original(host, *args, **kwargs)

    guarded.__name__ = name
    setattr(_socket, name, guarded)


for _name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
    _guard_lookup(_name)
'''.replace("__CSIA_NETWORK_MESSAGE__", NETWORK_BLOCKED_MESSAGE)


def _descendants(pid: int) -> list[Any]:
    if psutil is None:
        return []
    try:
        return list(psutil.Process(pid).children(recursive=True))
    except Exception:  # NoSuchProcess, AccessDenied
        return []


def _kill_all(procs: Sequence[Any]) -> None:
    for p in procs:
        with contextlib.suppress(Exception):  # already gone
            p.kill()


# --------------------------------------------------------------------------- Windows: Job Objects
if sys.platform == "win32":
    import ctypes

    _HANDLE = ctypes.c_void_p
    _DWORD = ctypes.c_uint32

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_uint64)
            for n in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", _DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", _DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", _DWORD),
            ("SchedulingClass", _DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _BasicAccounting(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", ctypes.c_int64),
            ("TotalKernelTime", ctypes.c_int64),
            ("ThisPeriodTotalUserTime", ctypes.c_int64),
            ("ThisPeriodTotalKernelTime", ctypes.c_int64),
            ("TotalPageFaultCount", _DWORD),
            ("TotalProcesses", _DWORD),
            ("ActiveProcesses", _DWORD),
            ("TotalTerminatedProcesses", _DWORD),
        ]

    _JOB_BASIC_ACCOUNTING = 1
    _JOB_EXTENDED_LIMITS = 9
    _LIMIT_JOB_TIME = 0x4
    _LIMIT_ACTIVE_PROCESS = 0x8
    _LIMIT_JOB_MEMORY = 0x200
    _LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x400
    _LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _PROCESS_RIGHTS = 0x0001 | 0x0100 | 0x0800 | 0x1000  # TERMINATE | SET_QUOTA | SUSPEND_RESUME | QUERY_LTD
    CREATION_FLAGS = 0x00000004 | 0x00000200 | 0x08000000  # SUSPENDED | NEW_PROCESS_GROUP | NO_WINDOW

    @functools.cache
    def _win_api() -> tuple[Any, Any]:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = _HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        k32.SetInformationJobObject.restype = ctypes.c_int
        k32.SetInformationJobObject.argtypes = [_HANDLE, ctypes.c_int, ctypes.c_void_p, _DWORD]
        k32.QueryInformationJobObject.restype = ctypes.c_int
        k32.QueryInformationJobObject.argtypes = [
            _HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            _DWORD,
            ctypes.c_void_p,
        ]
        k32.AssignProcessToJobObject.restype = ctypes.c_int
        k32.AssignProcessToJobObject.argtypes = [_HANDLE, _HANDLE]
        k32.TerminateJobObject.restype = ctypes.c_int
        k32.TerminateJobObject.argtypes = [_HANDLE, ctypes.c_uint]
        k32.OpenProcess.restype = _HANDLE
        k32.OpenProcess.argtypes = [_DWORD, ctypes.c_int, _DWORD]
        k32.CloseHandle.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [_HANDLE]
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.restype = ctypes.c_long
        ntdll.NtResumeProcess.argtypes = [_HANDLE]
        return k32, ntdll

    class WindowsJob:
        """A Job Object holding the candidate's whole process tree (children cannot break away)."""

        def __init__(self, limits: Limits) -> None:
            self.k32, self.ntdll = _win_api()
            self.handle = self.k32.CreateJobObjectW(None, None)
            if not self.handle:
                raise SandboxError(f"CreateJobObject failed (error {ctypes.get_last_error()})")
            self.limits = limits
            info = _ExtendedLimits()
            flags = _LIMIT_KILL_ON_JOB_CLOSE | _LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            if limits.memory_bytes:
                flags |= _LIMIT_JOB_MEMORY
                info.JobMemoryLimit = limits.memory_bytes
            if limits.max_procs:
                flags |= _LIMIT_ACTIVE_PROCESS
                info.BasicLimitInformation.ActiveProcessLimit = limits.max_procs
            if limits.cpu_time_s:
                flags |= _LIMIT_JOB_TIME
                info.BasicLimitInformation.PerJobUserTimeLimit = int(limits.cpu_time_s * 10_000_000)
            info.BasicLimitInformation.LimitFlags = flags
            ok = self.k32.SetInformationJobObject(
                self.handle, _JOB_EXTENDED_LIMITS, ctypes.byref(info), ctypes.sizeof(info)
            )
            if not ok:
                err = ctypes.get_last_error()
                self.close()
                raise SandboxError(f"SetInformationJobObject failed (error {err})")

        def adopt(self, pid: int) -> None:
            """Assign a process created suspended to the job, then resume it (no child escapes the job)."""
            h = self.k32.OpenProcess(_PROCESS_RIGHTS, 0, pid)
            if not h:
                raise SandboxError(f"OpenProcess({pid}) failed (error {ctypes.get_last_error()})")
            try:
                if not self.k32.AssignProcessToJobObject(self.handle, h):
                    raise SandboxError(f"AssignProcessToJobObject failed (error {ctypes.get_last_error()})")
                status = self.ntdll.NtResumeProcess(h)
                if status != 0:
                    raise SandboxError(f"NtResumeProcess failed (status {status:#x})")
            finally:
                self.k32.CloseHandle(h)

        def stats(self) -> tuple[float | None, int | None]:
            """(total user CPU seconds, peak job memory in bytes)."""
            acct, ext = _BasicAccounting(), _ExtendedLimits()
            cpu = peak = None
            if self.handle and self.k32.QueryInformationJobObject(
                self.handle, _JOB_BASIC_ACCOUNTING, ctypes.byref(acct), ctypes.sizeof(acct), None
            ):
                cpu = acct.TotalUserTime / 10_000_000
            if self.handle and self.k32.QueryInformationJobObject(
                self.handle, _JOB_EXTENDED_LIMITS, ctypes.byref(ext), ctypes.sizeof(ext), None
            ):
                peak = int(ext.PeakJobMemoryUsed)
            return cpu, peak

        def terminate(self) -> None:
            if self.handle:
                self.k32.TerminateJobObject(self.handle, 1)

        def close(self) -> None:
            if self.handle:
                self.k32.CloseHandle(self.handle)  # KILL_ON_JOB_CLOSE: anything left dies here
                self.handle = None

# --------------------------------------------------------------------------- POSIX: rlimits, sessions
else:
    import resource
    import signal

    def _rlimit_pairs(limits: Limits) -> list[tuple[int, int]]:
        pairs = [(resource.RLIMIT_CORE, 0)]
        if limits.cpu_time_s:
            pairs.append((resource.RLIMIT_CPU, math.ceil(limits.cpu_time_s)))
        if limits.memory_bytes:
            pairs.append((resource.RLIMIT_AS, limits.memory_bytes))
        if limits.file_size_bytes:
            pairs.append((resource.RLIMIT_FSIZE, limits.file_size_bytes))
        if limits.max_procs and psutil is not None:
            # RLIMIT_NPROC is checked against every task of the real user (Linux counts threads, not just
            # processes), so the cap is relative to the user's current thread count. Counting processes only
            # made fork() fail with EAGAIN whenever other processes of the user (e.g. test workers with
            # PyTorch loaded) held many threads.
            uid = os.getuid()
            current = 0
            for p in psutil.process_iter(["uids", "num_threads"]):
                uids, threads = p.info["uids"], p.info["num_threads"]
                if uids and uids.real == uid:
                    current += threads or 1
            pairs.append((resource.RLIMIT_NPROC, current + limits.max_procs))
        return pairs

    def _make_preexec(pairs: list[tuple[int, int]]) -> Any:
        def preexec() -> None:  # runs in the child between fork and exec
            for res, value in pairs:
                _soft, hard = resource.getrlimit(res)
                v = value if hard == resource.RLIM_INFINITY else min(value, hard)
                resource.setrlimit(res, (v, v))

        return preexec

    @functools.cache
    def unshare_prefix() -> tuple[str, ...]:
        """Unprivileged network (+PID) namespace if the kernel allows it, else ``()``.

        ``--map-current-user`` (util-linux ≥ 2.38), never ``--map-root-user``: as namespace root the candidate
        would bypass the read-only permissions of the files it owns. Without that option there is no namespace.
        """
        exe = shutil.which("unshare")
        if exe is None:
            return ()
        for flags in (
            ("--user", "--map-current-user", "--net", "--pid", "--fork", "--kill-child"),
            ("--user", "--map-current-user", "--net"),
        ):
            try:
                r = subprocess.run([exe, *flags, "--", "true"], capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if r.returncode == 0:
                return (exe, *flags, "--")
        return ()

    def _kill_group(pid: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)


# --------------------------------------------------------------------------- the sandbox
class SubprocessSandbox(Sandbox):
    """Weak sandbox: scrubbed environment, OS limits, Python network guard (see the module docstring)."""

    kind = "subprocess"

    def __init__(
        self,
        *,
        bash_path: str | None = None,
        python: str | None = None,
        scratch_dir: str | Path | None = None,
        keep_scratch: bool = False,
        tail_chars: int = 4000,
        posix_unshare: bool = True,
        extra_path: Sequence[str] = (),
    ) -> None:
        self.bash = find_bash(bash_path)
        self.python = interpreter_path(python or sys.executable)
        self.scratch_dir = Path(scratch_dir) if scratch_dir else None
        if self.scratch_dir:
            self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.keep_scratch = keep_scratch
        self.tail_chars = tail_chars
        self.posix_unshare = posix_unshare
        self.extra_path = list(extra_path)

    def guest_path(self, mount: Mount) -> str:
        return host_path(mount.source)  # no relocation without containers: the command sees the host path

    # ------------------------------------------------------------------ environment
    def environment(
        self, extra: Mapping[str, str] | None, limits: Limits, scratch: Path, *, network_guard: bool
    ) -> dict[str, str]:
        """The complete child environment (nothing is inherited except a few Windows system variables)."""
        home, tmp = scratch / "home", scratch / "tmp"
        env: dict[str, str] = {}
        if sys.platform == "win32":
            for k in (
                "SYSTEMROOT",
                "WINDIR",
                "PATHEXT",
                "NUMBER_OF_PROCESSORS",
                "PROCESSOR_ARCHITECTURE",
                "OS",
            ):
                if os.environ.get(k):
                    env[k] = os.environ[k]
        dirs = [str(Path(self.bash).parent), str(Path(self.python).parent), *self.extra_path]
        if sys.platform != "win32":
            dirs += ["/usr/bin", "/bin"]
        env["PATH"] = os.pathsep.join(dict.fromkeys(dirs))
        env.update(sandbox_base_env(limits, home=host_path(home), tmp=host_path(tmp), python=self.python))
        env["TMP"] = env["TEMP"] = host_path(tmp)
        env["XDG_CACHE_HOME"] = host_path(home / ".cache")
        if sys.platform == "win32":
            env["USERPROFILE"] = host_path(home)
            env["APPDATA"] = host_path(home / "AppData" / "Roaming")
            env["LOCALAPPDATA"] = host_path(home / "AppData" / "Local")
        if network_guard:
            env["PYTHONPATH"] = host_path(scratch / "pysite")
        env["CSIA_SANDBOX"] = self.kind
        env.update(check_env(extra))
        return env

    def _prepare_scratch(self, name: str, *, network_guard: bool) -> Path:
        scratch = Path(tempfile.mkdtemp(prefix=f"csia-sbx-{safe_name(name)}-", dir=self.scratch_dir))
        for sub in ("home", "tmp", "home/.cache", "home/AppData/Roaming", "home/AppData/Local"):
            (scratch / sub).mkdir(parents=True, exist_ok=True)
        if network_guard:
            (scratch / "pysite").mkdir()
            (scratch / "pysite" / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
        return scratch

    def _check_mounts(self, workdir: Path, mounts: Sequence[Mount]) -> None:
        for m in mounts:
            if not m.source.exists():
                if m.read_only:
                    raise SandboxError(f"read-only mount source {m.source} does not exist")
                m.source.mkdir(parents=True, exist_ok=True)
            if m.read_only:
                if is_within(m.source, workdir) or is_within(workdir, m.source):
                    raise SandboxError(
                        f"read-only mount {m.source} must lie outside the working dir {workdir}"
                    )
                if m.protect_source:
                    make_read_only(m.source)

    # ------------------------------------------------------------------ run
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
        workdir = Path(workdir).resolve()
        if not workdir.is_dir():
            raise SandboxError(f"working directory {workdir} does not exist")
        self._check_mounts(workdir, mounts)
        logs = Path(log_dir) if log_dir is not None else workdir.parent / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stdout_path, stderr_path = (
            logs / f"{safe_name(name)}.stdout.log",
            logs / f"{safe_name(name)}.stderr.log",
        )

        network_guard = not limits.network
        scratch = self._prepare_scratch(name, network_guard=network_guard)
        child_env = self.environment(env, limits, scratch, network_guard=network_guard)
        isolation = ["scrubbed-env", "scratch-home", "wall-timeout", "tree-kill"]
        if network_guard:
            isolation += ["python-socket-guard", "unreachable-proxy"]
        argv = [self.bash, "-c", command]
        if sys.platform != "win32" and network_guard and self.posix_unshare:
            prefix = unshare_prefix()
            if prefix:
                argv = [*prefix, *argv]
                isolation.append("netns" + ("+pidns" if "--pid" in prefix else ""))

        t0 = time.monotonic()
        timed_out = False
        killed: str | None = None
        cpu_used: float | None = None
        peak: int | None = None
        try:
            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                if sys.platform == "win32":
                    rc, timed_out, cpu_used, peak = self._run_windows(
                        argv, workdir, child_env, limits, out, err
                    )
                    isolation += ["job-object"]
                else:
                    rc, timed_out = self._run_posix(argv, workdir, child_env, limits, out, err)
                    isolation += ["rlimits", "new-session"]
        finally:
            if not self.keep_scratch:
                rmtree_force(scratch)
        duration = time.monotonic() - t0

        if timed_out:
            killed = "wall_time"
        elif sys.platform == "win32":
            if (
                rc != 0
                and cpu_used is not None
                and limits.cpu_time_s
                and cpu_used >= 0.98 * limits.cpu_time_s
            ):
                killed = "cpu_time"
            elif rc != 0 and peak is not None and limits.memory_bytes and peak >= 0.9 * limits.memory_bytes:
                killed = "memory"
        else:
            if rc == -int(signal.SIGXCPU):
                killed = "cpu_time"
            elif rc == -int(signal.SIGXFSZ):
                killed = "file_size"
        return ExecResult(
            command=command,
            argv=argv,
            returncode=rc,
            stdout_tail=read_tail(stdout_path, self.tail_chars),
            stderr_tail=read_tail(stderr_path, self.tail_chars),
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            duration_s=duration,
            timed_out=timed_out,
            killed_reason=killed,
            sandbox=self.kind,
            isolation=isolation,
            peak_memory_bytes=peak,
        )

    if sys.platform == "win32":

        def _run_windows(
            self, argv: list[str], workdir: Path, env: dict[str, str], limits: Limits, out: Any, err: Any
        ) -> tuple[int | None, bool, float | None, int | None]:
            job = WindowsJob(limits)
            timed_out = False
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=workdir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    creationflags=CREATION_FLAGS,
                )
                try:
                    job.adopt(proc.pid)
                except BaseException:
                    proc.kill()  # never let an unconfined (suspended) process run
                    proc.wait()
                    raise
                try:
                    rc: int | None = proc.wait(timeout=limits.wall_time_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    stragglers = _descendants(proc.pid)
                    job.terminate()
                    _kill_all(stragglers)
                    try:
                        rc = proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:  # pragma: no cover - TerminateJobObject is synchronous
                        proc.kill()
                        rc = None
                cpu, peak = job.stats()
                job.terminate()  # background processes left behind by the command die with it
                return rc, timed_out, cpu, peak
            finally:
                job.close()

    else:

        def _run_posix(
            self, argv: list[str], workdir: Path, env: dict[str, str], limits: Limits, out: Any, err: Any
        ) -> tuple[int | None, bool]:
            preexec = _make_preexec(_rlimit_pairs(limits))
            timed_out = False
            proc = subprocess.Popen(
                argv,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
                preexec_fn=preexec,  # documented caveat: preexec_fn and threads (docs/SECURITY.md)
                close_fds=True,
            )
            try:
                rc: int | None = proc.wait(timeout=limits.wall_time_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                stragglers = _descendants(proc.pid)
                _kill_group(proc.pid)
                _kill_all(stragglers)
                try:
                    rc = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:  # pragma: no cover
                    rc = None
            _kill_group(proc.pid)  # leftovers of the session (background jobs)
            return rc, timed_out


__all__ = ["NETWORK_BLOCKED_MESSAGE", "SITECUSTOMIZE", "SubprocessSandbox"]
