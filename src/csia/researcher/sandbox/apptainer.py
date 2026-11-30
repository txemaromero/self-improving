"""Apptainer sandbox for Slurm clusters, where Docker is usually unavailable.

Rendered command (``ApptainerSandbox.render``)::

    apptainer exec --containall --no-home --cleanenv --no-privs --net --network none
      --pwd /work/code --bind <code>:/work/code:rw --bind <protected>:/work/protected:ro ...
      --env K=V ... [--nv] [--memory M --cpus C --pids-limit N] <image.sif> bash -c <command>

``--containall`` gives fresh /tmp, IPC and PID namespaces and no host environment; the SIF image is
immutable (read-only root filesystem); ``--no-home`` hides the user's home and its credentials. Resource
limits come from Slurm's cgroups; Apptainer's own ``--memory/--cpus/--pids-limit`` need cgroups v2 delegation
and are off by default (``sandbox.apptainer_cgroups``). The wall-clock limit is enforced from the host.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from csia.researcher.sandbox.base import (
    ExecResult,
    Limits,
    Mount,
    Sandbox,
    SandboxError,
    bind_source,
    check_env,
    check_guest_target,
    read_tail,
    safe_name,
    sandbox_base_env,
)


class ApptainerSandbox(Sandbox):
    kind = "apptainer"

    def __init__(
        self,
        image: str,
        *,
        apptainer_bin: str = "apptainer",
        python: str = "python",
        cgroups: bool = False,
        extra_args: Sequence[str] = (),
        tail_chars: int = 4000,
        startup_grace_s: float = 30.0,
    ) -> None:
        if not image:
            raise SandboxError("ApptainerSandbox needs an image (a .sif path or a docker:// reference)")
        self.image = image
        self.apptainer_bin = apptainer_bin
        self.python = python
        self.cgroups = cgroups
        self.extra_args = list(extra_args)
        self.tail_chars = tail_chars
        self.startup_grace_s = startup_grace_s

    def _guest_cwd(self, workdir: Path, mounts: Sequence[Mount]) -> tuple[str, list[Mount]]:
        for m in mounts:
            if m.source.resolve() == Path(workdir).resolve():
                return check_guest_target(m.target), list(mounts)
        return "/work/cwd", [*mounts, Mount(Path(workdir), "/work/cwd", read_only=False)]

    def render(
        self,
        command: str,
        *,
        workdir: Path,
        env: Mapping[str, str] | None = None,
        limits: Limits,
        mounts: Sequence[Mount] = (),
    ) -> list[str]:
        """The full ``apptainer exec`` argv (pure: no Apptainer needed)."""
        cwd, all_mounts = self._guest_cwd(workdir, mounts)
        if limits.network:
            raise SandboxError("ApptainerSandbox does not provide network allowlists; use DockerSandbox")
        argv = [
            self.apptainer_bin,
            "exec",
            "--containall",
            "--no-home",
            "--cleanenv",
            "--no-privs",
            "--net",
            "--network",
            "none",
            "--pwd",
            cwd,
        ]
        for m in all_mounts:
            src = bind_source(m.source)
            argv += ["--bind", f"{src}:{check_guest_target(m.target)}:{'ro' if m.read_only else 'rw'}"]
        envs = sandbox_base_env(limits, home="/tmp", tmp="/tmp", python=self.python)
        envs["CSIA_SANDBOX"] = self.kind
        envs.update(check_env(env))
        for k, v in sorted(envs.items()):
            argv += ["--env", f"{k}={v}"]
        if limits.gpus:
            argv.append("--nv")
        if self.cgroups:
            if limits.memory_bytes:
                argv += ["--memory", str(limits.memory_bytes)]
            argv += ["--cpus", f"{limits.cpus:g}", "--pids-limit", str(limits.max_procs or 256)]
        argv += [*self.extra_args, self.image, "bash", "-c", command]
        return argv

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
        if shutil.which(self.apptainer_bin) is None:
            raise SandboxError(f"{self.apptainer_bin!r} not found on this host")
        argv = self.render(command, workdir=workdir, env=env, limits=limits, mounts=mounts)
        logs = Path(log_dir) if log_dir is not None else Path(workdir).parent / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        out_p, err_p = logs / f"{safe_name(name)}.stdout.log", logs / f"{safe_name(name)}.stderr.log"
        t0 = time.monotonic()
        timed_out = False
        with out_p.open("wb") as out, err_p.open("wb") as err:
            proc = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=os.name == "posix"
            )
            try:
                rc: int | None = proc.wait(timeout=limits.wall_time_s + self.startup_grace_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                if sys.platform != "win32":
                    os.killpg(proc.pid, signal.SIGKILL)  # the PID namespace dies with its init process
                else:  # pragma: no cover - Apptainer is Linux-only
                    proc.kill()
                rc = proc.wait()
        return ExecResult(
            command=command,
            argv=argv,
            returncode=rc,
            stdout_tail=read_tail(out_p, self.tail_chars),
            stderr_tail=read_tail(err_p, self.tail_chars),
            stdout_path=out_p,
            stderr_path=err_p,
            duration_s=time.monotonic() - t0,
            timed_out=timed_out,
            killed_reason="wall_time" if timed_out else None,
            sandbox=self.kind,
            isolation=["container", "containall", "no-home", "network-none", "read-only-image"],
        )


__all__ = ["ApptainerSandbox"]
