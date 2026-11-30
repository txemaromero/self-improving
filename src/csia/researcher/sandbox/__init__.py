"""Sandboxes for LLM-generated code (docs/SECURITY.md).

``subprocess`` is for ``smoke`` runs and tests only (weak isolation); ``docker`` and ``apptainer`` (Slurm) are the
isolation for code written by real LLMs.
"""

from __future__ import annotations

from csia.researcher.sandbox.apptainer import ApptainerSandbox
from csia.researcher.sandbox.base import (
    ExecResult,
    Limits,
    Mount,
    Sandbox,
    SandboxConfig,
    SandboxError,
    find_bash,
    find_tool,
)
from csia.researcher.sandbox.docker import DockerSandbox
from csia.researcher.sandbox.subprocess_sandbox import NETWORK_BLOCKED_MESSAGE, SubprocessSandbox


def make_sandbox(cfg: SandboxConfig, *, image: str | None = None) -> Sandbox:
    """Build the configured sandbox; ``image`` (the environment's) is used when ``cfg.image`` is unset."""
    if cfg.kind == "subprocess":
        return SubprocessSandbox(
            bash_path=cfg.bash_path,
            python=cfg.python,
            scratch_dir=cfg.scratch_dir,
            keep_scratch=cfg.keep_scratch,
            tail_chars=cfg.tail_chars,
            posix_unshare=cfg.posix_unshare,
        )
    img = cfg.image or image
    if not img:
        raise SandboxError(
            f"sandbox kind {cfg.kind!r} needs an image (sandbox.image or the environment's image)"
        )
    if cfg.kind == "docker":
        return DockerSandbox(
            img,
            docker_bin=cfg.docker_bin,
            python=cfg.python or "python",
            user=cfg.user,
            gpus=cfg.gpus,
            network_name=cfg.network_name,
            tmpfs_size=cfg.tmpfs_size,
            pull=cfg.pull,
            extra_args=cfg.extra_args,
            tail_chars=cfg.tail_chars,
            startup_grace_s=cfg.startup_grace_s,
        )
    return ApptainerSandbox(
        img,
        apptainer_bin=cfg.apptainer_bin,
        python=cfg.python or "python",
        cgroups=cfg.apptainer_cgroups,
        extra_args=cfg.extra_args,
        tail_chars=cfg.tail_chars,
        startup_grace_s=cfg.startup_grace_s,
    )


__all__ = [
    "NETWORK_BLOCKED_MESSAGE",
    "ApptainerSandbox",
    "DockerSandbox",
    "ExecResult",
    "Limits",
    "Mount",
    "Sandbox",
    "SandboxConfig",
    "SandboxError",
    "SubprocessSandbox",
    "find_bash",
    "find_tool",
    "make_sandbox",
]
