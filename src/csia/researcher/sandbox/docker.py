"""Docker sandbox: one ephemeral container per execution (docs/SECURITY.md).

Rendered command (``DockerSandbox.render``)::

    docker run --rm --name csia-<name>-<rand> --init --pull never
      --network none                       # or the allowlisted network, only if the environment needs one
      --user 65534:65534 --read-only --tmpfs /tmp:rw,nosuid,nodev,size=1g
      --cap-drop ALL --security-opt no-new-privileges
      --pids-limit N --cpus C --memory M --memory-swap M
      --ulimit fsize=F:F --ulimit cpu=T:T --ulimit core=0:0 [--gpus G]
      --workdir /work/code --env K=V ...
      -v <code>:/work/code:rw -v <protected>:/work/protected:ro ...
      --entrypoint bash <image> -c <command>

Nothing else from the host is visible: no home, no credentials, no Docker socket. The wall-clock limit is
enforced from the host (``docker kill`` on expiry).
"""

from __future__ import annotations

import logging
import os
import secrets
import shutil
import subprocess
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
    make_writable,
    read_tail,
    safe_name,
    sandbox_base_env,
)

log = logging.getLogger(__name__)


class DockerSandbox(Sandbox):
    """Ephemeral, unprivileged, network-less container (Docker on the worker host)."""

    kind = "docker"

    def __init__(
        self,
        image: str,
        *,
        docker_bin: str = "docker",
        python: str = "python",
        user: str = "65534:65534",
        gpus: str | None = None,
        network_name: str | None = None,
        tmpfs_size: str = "1g",
        pull: str = "never",
        extra_args: Sequence[str] = (),
        tail_chars: int = 4000,
        startup_grace_s: float = 30.0,
    ) -> None:
        if not image:
            raise SandboxError("DockerSandbox needs an image (sandbox.image or the environment's image)")
        if "@sha256:" not in image:
            log.warning(
                "docker image %r is not pinned by digest (docs/SECURITY.md recommends image@sha256:…)", image
            )
        self.image = image
        self.docker_bin = docker_bin
        self.python = python
        self.user = user
        self.gpus = gpus
        self.network_name = network_name
        self.tmpfs_size = tmpfs_size
        self.pull = pull
        self.extra_args = list(extra_args)
        self.tail_chars = tail_chars
        self.startup_grace_s = startup_grace_s

    # ------------------------------------------------------------------ rendering
    def _guest_cwd(self, workdir: Path, mounts: Sequence[Mount]) -> tuple[str, list[Mount]]:
        for m in mounts:
            if m.source.resolve() == Path(workdir).resolve():
                return check_guest_target(m.target), list(mounts)
        return "/work/cwd", [*mounts, Mount(Path(workdir), "/work/cwd", read_only=False)]

    def container_env(self, env: Mapping[str, str] | None, limits: Limits) -> dict[str, str]:
        out = sandbox_base_env(limits, home="/tmp", tmp="/tmp", python=self.python)
        out["CSIA_SANDBOX"] = self.kind
        out.update(check_env(env))
        return out

    def render(
        self,
        command: str,
        *,
        workdir: Path,
        env: Mapping[str, str] | None = None,
        limits: Limits,
        mounts: Sequence[Mount] = (),
        container_name: str = "csia-exec",
    ) -> list[str]:
        """The full ``docker run`` argv (pure: no Docker needed, used by the tests)."""
        cwd, all_mounts = self._guest_cwd(workdir, mounts)
        if limits.network:
            if not self.network_name:
                raise SandboxError(
                    "the environment requests network access: set sandbox.network_name to a pre-created Docker "
                    "network with an egress allowlist (the default bridge is never used)"
                )
            network = self.network_name
        else:
            network = "none"
        argv = [
            self.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--init",
            "--pull",
            self.pull,
            "--network",
            network,
            "--user",
            self.user,
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,nosuid,nodev,size={self.tmpfs_size}",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(limits.max_procs or 256),
            "--cpus",
            f"{limits.cpus:g}",
        ]
        if limits.memory_bytes:
            argv += ["--memory", f"{limits.memory_bytes}b", "--memory-swap", f"{limits.memory_bytes}b"]
        if limits.file_size_bytes:
            argv += ["--ulimit", f"fsize={limits.file_size_bytes}:{limits.file_size_bytes}"]
        if limits.cpu_time_s:
            cpu = int(limits.cpu_time_s) + 1
            argv += ["--ulimit", f"cpu={cpu}:{cpu}"]
        argv += ["--ulimit", "core=0:0"]
        gpus = self.gpus or (str(limits.gpus) if limits.gpus else None)
        if gpus:
            argv += ["--gpus", gpus]
        argv += ["--workdir", cwd]
        for k, v in sorted(self.container_env(env, limits).items()):
            argv += ["--env", f"{k}={v}"]
        for m in all_mounts:
            argv += [
                "-v",
                f"{bind_source(m.source)}:{check_guest_target(m.target)}:{'ro' if m.read_only else 'rw'}",
            ]
        argv += [*self.extra_args, "--entrypoint", "bash", self.image, "-c", command]
        return argv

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
        if shutil.which(self.docker_bin) is None:
            raise SandboxError(f"{self.docker_bin!r} not found on this host")
        container = f"csia-{safe_name(name)}-{secrets.token_hex(4)}".lower()
        argv = self.render(
            command, workdir=workdir, env=env, limits=limits, mounts=mounts, container_name=container
        )
        _cwd, all_mounts = self._guest_cwd(workdir, mounts)
        if self.user != "0:0" and os.name == "posix":
            # Bind mounts keep host ownership; the unprivileged container user needs explicit permission.
            for m in all_mounts:
                if m.read_only:
                    _make_world_readable(m.source)
                else:
                    make_writable(m.source, everyone=True)
        logs = Path(log_dir) if log_dir is not None else Path(workdir).parent / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        out_p, err_p = logs / f"{safe_name(name)}.stdout.log", logs / f"{safe_name(name)}.stderr.log"
        t0 = time.monotonic()
        timed_out = False
        with out_p.open("wb") as out, err_p.open("wb") as err:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
            try:
                rc: int | None = proc.wait(timeout=limits.wall_time_s + self.startup_grace_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                subprocess.run(
                    [self.docker_bin, "kill", container], capture_output=True, check=False, timeout=60
                )
                proc.kill()
                rc = proc.wait()
            finally:
                subprocess.run(
                    [self.docker_bin, "rm", "-f", container], capture_output=True, check=False, timeout=60
                )
        killed = "wall_time" if timed_out else ("memory" if rc == 137 else None)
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
            killed_reason=killed,
            sandbox=self.kind,
            isolation=[
                "container",
                "network-none"
                if not (limits.network and self.network_name)
                else f"network-{self.network_name}",
                "unprivileged-user",
                "read-only-rootfs",
                "cap-drop-all",
                "no-new-privileges",
                "cgroup-limits",
            ],
        )


def _make_world_readable(root: Path) -> None:
    for p in [root, *root.rglob("*")] if root.is_dir() else [root]:
        if not p.is_symlink():
            mode = p.stat().st_mode | 0o444 | (0o111 if p.is_dir() else 0)
            p.chmod(mode)


__all__ = ["DockerSandbox"]
