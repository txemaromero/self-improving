"""Test-suite guards (docs/ARCHITECTURE.md §2 and §9).

* No network: ``socket.connect`` raises unless the test is marked ``network`` and ``--allow-network``.
* No real LLM backends: ``CSIA_FORBID_REAL_LLM`` makes constructing one an error.
* Hugging Face libraries run offline.
* ``gpu`` tests are skipped without CUDA; ``posix_only`` tests are skipped on Windows.
"""

from __future__ import annotations

import os
import socket
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ["CSIA_FORBID_REAL_LLM"] = "1"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--allow-network", action="store_true", help="run tests marked 'network'")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:  # pragma: no cover
        has_cuda = False
    for item in items:
        if "gpu" in item.keywords and not has_cuda:
            item.add_marker(pytest.mark.skip(reason="needs a CUDA GPU"))
        if "posix_only" in item.keywords and sys.platform == "win32":
            item.add_marker(pytest.mark.skip(reason="POSIX-only feature"))
        if "network" in item.keywords and not config.getoption("--allow-network"):
            item.add_marker(pytest.mark.skip(reason="network tests need --allow-network"))


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if "network" in request.keywords and request.config.getoption("--allow-network"):
        return
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo
    local_hosts = ("127.0.0.1", "::1", "localhost", None, "")

    def guarded_getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        if host not in local_hosts:
            raise NetworkBlocked(f"network access attempted in a test: DNS lookup of {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    def guarded(self: socket.socket, address: object) -> None:
        # Unix sockets / local socketpairs (used by asyncio on some platforms) are fine.
        if self.family == getattr(socket, "AF_UNIX", object()):
            return real_connect(self, address)  # type: ignore[arg-type]
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost"):
            return real_connect(self, address)  # type: ignore[arg-type]
        raise NetworkBlocked(f"network access attempted in a test: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Run the test inside a fresh directory (relative ./artifacts, ./cache stay isolated)."""
    monkeypatch.chdir(tmp_path)
    yield tmp_path


@pytest.fixture(scope="session")
def tiny_corpus() -> list[str]:
    from csia.core.demo import TinyCorpusConfig, synthetic_corpus

    return synthetic_corpus(TinyCorpusConfig(n_docs=120, sentences_per_doc=6), seed=0)


@pytest.fixture(scope="session")
def tiny_tokenizer(tiny_corpus: list[str]):  # type: ignore[no-untyped-def]
    from csia.core.models import train_bpe_tokenizer

    return train_bpe_tokenizer(tiny_corpus, vocab_size=320, special_tokens=["<sep>"])
