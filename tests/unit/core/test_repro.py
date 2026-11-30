import json
import random
from pathlib import Path

import numpy as np
import torch

from csia.core.repro import RunManifest, derive_seed, seed_everything, stable_hash


def test_derive_seed_is_stable_and_order_sensitive() -> None:
    assert derive_seed(0, "a", 1) == derive_seed(0, "a", 1)
    assert derive_seed(0, "a", 1) != derive_seed(0, 1, "a")
    assert derive_seed(0, "a") != derive_seed(1, "a")
    assert 0 <= derive_seed(123, "x") < 2**31 - 1


def test_seed_everything_makes_all_rngs_reproducible() -> None:
    seed_everything(7)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    seed_everything(7)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b


def test_stable_hash_ignores_key_order() -> None:
    assert stable_hash({"a": 1, "b": [1, 2]}) == stable_hash({"b": [1, 2], "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})


def test_manifest_contents(tmp_path: Path) -> None:
    m = RunManifest.collect(5, {"x": 1}, tmp_path, note="t")
    m.write(tmp_path / "manifest.json")
    data = json.loads((tmp_path / "manifest.json").read_text())
    assert data["seed"] == 5
    assert data["config_hash"] == stable_hash({"x": 1})
    assert data["git_commit"] == "nogit"  # tmp_path is not a repository
    assert "torch" in data["packages"]
    assert data["extra"] == {"note": "t"}
