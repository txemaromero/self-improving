"""Sandboxes for LLM-generated code (docs/SECURITY.md).

Only trusted test commands run here (never LLM output), through the subprocess sandbox. Docker and Apptainer
are tested by rendering their command lines; a real Docker run needs a POSIX host with the image pre-pulled.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from csia.researcher.env.base import ResourceSpec
from csia.researcher.sandbox import (
    NETWORK_BLOCKED_MESSAGE,
    ApptainerSandbox,
    DockerSandbox,
    Limits,
    Mount,
    SandboxConfig,
    SandboxError,
    SubprocessSandbox,
    find_bash,
    make_sandbox,
)
from csia.researcher.sandbox.base import check_env, interpreter_path, make_read_only

LIMITS = Limits(wall_time_s=20, cpu_time_s=20, memory_bytes=1 * 2**30, max_procs=64, file_size_bytes=2**28)


@pytest.fixture
def sandbox(tmp_path: Path) -> SubprocessSandbox:
    return SubprocessSandbox(scratch_dir=tmp_path / "scratch")


@pytest.fixture
def code(tmp_path: Path) -> Path:
    d = tmp_path / "work" / "code"
    d.mkdir(parents=True)
    return d


def py(snippet: str) -> str:
    """A bash command running a Python snippet with the sandbox interpreter."""
    return f'"$PYTHON" -c "{snippet}"'


def wait_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return True
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


# --------------------------------------------------------------------------- basics
def test_interpreter_path_keeps_the_virtualenv_symlink(tmp_path: Path) -> None:
    # A venv's bin/python is a symlink to the base interpreter; resolving it loses the venv's site-packages
    # (CI failure on Linux: "No module named 'numpy'" inside the sandbox).
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(sys.executable)
    except OSError:
        pytest.skip("symlinks not permitted on this host")
    assert interpreter_path(link) == link.as_posix()
    assert SubprocessSandbox(python=str(link)).python == link.as_posix()


def test_runs_command_and_writes_full_logs(sandbox: SubprocessSandbox, code: Path, tmp_path: Path) -> None:
    res = sandbox.run(
        "echo out; echo err >&2; exit 3", workdir=code, limits=LIMITS, log_dir=tmp_path / "logs"
    )
    assert res.returncode == 3 and not res.ok and not res.timed_out
    assert res.stdout_tail.strip() == "out" and res.stderr_tail.strip() == "err"
    assert res.stdout_path.read_text().strip() == "out" and res.stdout_path.parent == tmp_path / "logs"
    assert "scrubbed-env" in res.isolation and res.sandbox == "subprocess"
    ok = sandbox.run(py("import numpy; print(numpy.ones(2).sum())"), workdir=code, limits=LIMITS)
    assert ok.ok and ok.stdout_tail.strip() == "2.0"
    assert not list((tmp_path / "scratch").iterdir())  # per-run scratch (HOME, TMP) is removed


def test_never_picks_wsl_bash() -> None:
    bash = find_bash()
    assert Path(bash).is_file()
    if sys.platform == "win32":
        assert "system32" not in bash.lower() and "windowsapps" not in bash.lower()


def test_environment_is_scrubbed(
    sandbox: SubprocessSandbox, code: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k, v in {
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "OPENAI_API_KEY": "sk-secret",
        "HF_TOKEN": "hf_secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "GITHUB_TOKEN": "ghp_secret",
    }.items():
        monkeypatch.setenv(k, v)
    res = sandbox.run("env", workdir=code, limits=LIMITS)
    assert res.ok
    env = dict(line.split("=", 1) for line in res.stdout_tail.splitlines() if "=" in line)
    for secret in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
    ):
        assert secret not in env
    assert "secret" not in res.stdout_tail
    assert "csia-sbx-" in env["HOME"] and env["https_proxy"] == "http://127.0.0.1:9"
    assert env["HF_HUB_OFFLINE"] == "1" and env["CSIA_SANDBOX"] == "subprocess"
    with pytest.raises(ValueError, match="credential"):
        check_env({"ANTHROPIC_API_KEY": "x"})
    with pytest.raises(ValueError, match="credential"):
        sandbox.run("true", workdir=code, env={"MY_SERVICE_TOKEN": "x"}, limits=LIMITS)


# --------------------------------------------------------------------------- network
def test_remote_connections_and_lookups_fail(sandbox: SubprocessSandbox, code: Path) -> None:
    # 192.0.2.1 is TEST-NET-1 (RFC 5737): never routed, so nothing is reached even if the guard failed.
    connect = sandbox.run(
        py("import socket; socket.create_connection(('192.0.2.1', 80), timeout=2)"),
        workdir=code,
        limits=LIMITS,
    )
    assert connect.returncode != 0 and NETWORK_BLOCKED_MESSAGE in connect.stderr_tail
    raw = sandbox.run(
        py("import socket; s = socket.socket(); s.settimeout(2); s.connect(('192.0.2.1', 80))"),
        workdir=code,
        limits=LIMITS,
    )
    assert raw.returncode != 0 and NETWORK_BLOCKED_MESSAGE in raw.stderr_tail
    dns = sandbox.run(
        py("import socket; socket.getaddrinfo('example.com', 443)"), workdir=code, limits=LIMITS
    )
    assert dns.returncode != 0 and NETWORK_BLOCKED_MESSAGE in dns.stderr_tail
    # loopback stays usable (asyncio, local IPC) for the Python guard; a fresh Linux network namespace (when
    # unshare is allowed) has its loopback interface down, which is stricter still
    local = sandbox.run(
        py(
            "import socket; srv = socket.socket(); srv.bind(('127.0.0.1', 0)); srv.listen(1); "
            "c = socket.create_connection(srv.getsockname(), timeout=2); print('local ok')"
        ),
        workdir=code,
        limits=LIMITS,
    )
    if not any(i.startswith("netns") for i in local.isolation):
        assert local.ok and "local ok" in local.stdout_tail


# --------------------------------------------------------------------------- limits
def test_wall_time_kills_the_whole_process_tree(sandbox: SubprocessSandbox, code: Path) -> None:
    cmd = py(
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
        "open('child.pid', 'w').write(str(p.pid)); time.sleep(120)"
    )
    t0 = time.monotonic()
    res = sandbox.run(cmd, workdir=code, limits=Limits(wall_time_s=3, max_procs=64))
    elapsed = time.monotonic() - t0
    assert res.timed_out and res.killed_reason == "wall_time" and not res.ok
    assert elapsed < 15
    child = int((code / "child.pid").read_text())
    assert wait_gone(child), "grandchild survived the timeout"


def test_background_processes_die_with_the_command(sandbox: SubprocessSandbox, code: Path) -> None:
    cmd = py(
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
        "open('bg.pid', 'w').write(str(p.pid))"
    )
    res = sandbox.run(cmd, workdir=code, limits=LIMITS)
    assert res.ok and not res.timed_out
    assert wait_gone(int((code / "bg.pid").read_text())), (
        "a background process outlived the sandboxed command"
    )


@pytest.mark.posix_only
def test_process_limit_is_relative_to_the_users_threads(sandbox: SubprocessSandbox, code: Path) -> None:
    # Regression: Linux checks RLIMIT_NPROC against every *thread* of the user. The cap used to be "processes
    # of the user + max_procs", so when other processes held many threads (test workers with PyTorch loaded)
    # fork() failed with EAGAIN and sandboxed commands that start a child process failed at random.
    import threading

    stop = threading.Event()
    threads = [threading.Thread(target=stop.wait, daemon=True) for _ in range(100)]
    for t in threads:
        t.start()
    try:
        cmd = py("import subprocess, sys; subprocess.run([sys.executable, '-c', 'print(42)'], check=True)")
        res = sandbox.run(cmd, workdir=code, limits=Limits(wall_time_s=20, max_procs=8))
        assert res.ok and res.stdout_tail.strip() == "42", res.stderr_tail
    finally:
        stop.set()
        for t in threads:
            t.join()


def test_memory_limit(sandbox: SubprocessSandbox, code: Path) -> None:
    lim = Limits(wall_time_s=30, memory_bytes=512 * 2**20, max_procs=64)
    small = sandbox.run(py("x = bytearray(64 * 2**20); print(len(x))"), workdir=code, limits=lim)
    assert small.ok, small.stderr_tail
    big = sandbox.run(py("x = bytearray(2 * 2**30); print(len(x))"), workdir=code, limits=lim)
    assert big.returncode != 0 and "MemoryError" in big.stderr_tail


def test_limits_from_resources() -> None:
    r = ResourceSpec(cpus=2, memory_gb=1.5, disk_gb=0.5, time_limit_s=100, eval_time_limit_s=10)
    run, ev = Limits.from_resources(r, phase="run"), Limits.from_resources(r, phase="eval", max_procs=8)
    assert run.wall_time_s == 100 and ev.wall_time_s == 10 and ev.max_procs == 8
    assert run.cpu_time_s == 200 and run.memory_bytes == int(1.5 * 2**30) and run.file_size_bytes == 2**29
    assert run.network is False and run.cpus == 2


# --------------------------------------------------------------------------- read-only mounts
def test_read_only_mounts(sandbox: SubprocessSandbox, code: Path, tmp_path: Path) -> None:
    prot = tmp_path / "work" / "protected"
    prot.mkdir()
    (prot / "evaluate.py").write_text("print('evaluator')\n")
    mount = Mount(prot, "/work/protected", read_only=True)
    target = sandbox.guest_path(mount)
    res = sandbox.run(
        py("open(r'" + target + "/evaluate.py', 'a').write('# tampered')"),
        workdir=code,
        env={"PROTECTED_DIR": target},
        limits=LIMITS,
        mounts=[mount],
    )
    assert res.returncode != 0 and "PermissionError" in res.stderr_tail
    assert (prot / "evaluate.py").read_text() == "print('evaluator')\n"
    (code / "sub").mkdir()
    with pytest.raises(SandboxError, match="outside the working dir"):
        sandbox.run("true", workdir=code, limits=LIMITS, mounts=[Mount(code / "sub", "/x", read_only=True)])


# --------------------------------------------------------------------------- containers (rendering only)
def _mounts(tmp_path: Path) -> tuple[Path, list[Mount]]:
    code, out, prot = tmp_path / "code", tmp_path / "output", tmp_path / "protected"
    for d in (code, out, prot):
        d.mkdir(exist_ok=True)
    return code, [
        Mount(code, "/work/code", read_only=False),
        Mount(out, "/work/output", read_only=False),
        Mount(prot, "/work/protected", read_only=True),
    ]


def test_docker_command_rendering(tmp_path: Path) -> None:
    code, mounts = _mounts(tmp_path)
    sb = DockerSandbox("python:3.11-slim@sha256:" + "0" * 64)
    lim = Limits.from_resources(ResourceSpec(cpus=2, gpus=1, memory_gb=1.0, time_limit_s=60))
    argv = sb.render(
        "bash run.sh",
        workdir=code,
        env={"OUTPUT_DIR": "/work/output"},
        limits=lim,
        mounts=mounts,
        container_name="c1",
    )
    joined = " ".join(argv)
    for flag in (
        "run --rm --name c1",
        "--network none",
        "--user 65534:65534",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 256",
        "--cpus 2",
        f"--memory {2**30}b",
        f"--memory-swap {2**30}b",
        "--gpus 1",
        "--pull never",
        "--workdir /work/code",
        "--env OUTPUT_DIR=/work/output",
        "--env HOME=/tmp",
    ):
        assert flag in joined, flag
    assert f"{(tmp_path / 'protected').resolve()}:/work/protected:ro" in argv
    assert f"{(tmp_path / 'code').resolve()}:/work/code:rw" in argv
    assert argv[-5:] == ["--entrypoint", "bash", "python:3.11-slim@sha256:" + "0" * 64, "-c", "bash run.sh"]
    assert "--tmpfs" in argv and not any("API_KEY" in a for a in argv)
    with pytest.raises(SandboxError, match="network_name"):
        sb.render("true", workdir=code, limits=Limits(wall_time_s=1, network=True), mounts=mounts)
    allow = DockerSandbox("img", network_name="csia-egress-allowlist")
    argv = allow.render("true", workdir=code, limits=Limits(wall_time_s=1, network=True), mounts=mounts)
    assert "csia-egress-allowlist" in argv and "none" not in argv
    with pytest.raises(ValueError, match="credential"):
        sb.render("true", workdir=code, env={"AWS_ACCESS_KEY_ID": "x"}, limits=lim, mounts=mounts)


def test_apptainer_command_rendering(tmp_path: Path) -> None:
    code, mounts = _mounts(tmp_path)
    sb = ApptainerSandbox("/images/toy.sif")
    argv = sb.render("bash run.sh", workdir=code, limits=Limits(wall_time_s=5, gpus=1), mounts=mounts)
    joined = " ".join(argv)
    for flag in (
        "exec --containall --no-home --cleanenv",
        "--net --network none",
        "--pwd /work/code",
        "--nv",
    ):
        assert flag in joined, flag
    assert f"{(tmp_path / 'protected').resolve()}:/work/protected:ro" in argv
    assert argv[-4:] == ["/images/toy.sif", "bash", "-c", "bash run.sh"]


def test_make_sandbox_factory(tmp_path: Path) -> None:
    assert isinstance(make_sandbox(SandboxConfig()), SubprocessSandbox)
    assert isinstance(make_sandbox(SandboxConfig(kind="docker"), image="python:3.11-slim"), DockerSandbox)
    assert isinstance(make_sandbox(SandboxConfig(kind="apptainer", image="x.sif")), ApptainerSandbox)
    with pytest.raises(SandboxError, match="image"):
        make_sandbox(SandboxConfig(kind="docker"))
    with pytest.raises(ValueError):
        SandboxConfig.model_validate({"kind": "docker", "unknown": 1})


def test_make_read_only_is_reversible(tmp_path: Path) -> None:
    d = tmp_path / "ro"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "f.txt").write_text("x")
    make_read_only(d)
    with pytest.raises(PermissionError):
        (d / "sub" / "f.txt").write_text("y")
    from csia.researcher.sandbox.base import rmtree_force

    rmtree_force(d)
    assert not d.exists()


@pytest.mark.posix_only
@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")
def test_real_docker_run_has_no_network(tmp_path: Path) -> None:
    image = "python:3.11-slim"
    if (
        subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode
        != 0
    ):
        pytest.skip(f"{image} not pulled (tests never pull images)")
    code, mounts = _mounts(tmp_path)
    sb = DockerSandbox(image)
    res = sb.run(
        py("import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)") + "; echo rc=$?",
        workdir=code,
        limits=Limits(wall_time_s=60, memory_bytes=512 * 2**20),
        mounts=mounts,
    )
    assert "rc=1" in res.stdout_tail
