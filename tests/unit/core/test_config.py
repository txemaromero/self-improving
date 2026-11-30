from pathlib import Path

import pytest

from csia.core.config import (
    ConfigError,
    ExperimentConfig,
    apply_overrides,
    deep_merge,
    dump_yaml,
    load_config,
    load_yaml_with_defaults,
    parse_override,
)


def write(p: Path, text: str) -> Path:
    p.write_text(text, encoding="utf-8")
    return p


def test_deep_merge_merges_mappings_and_replaces_lists() -> None:
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 1}
    out = deep_merge(base, {"a": {"y": [3]}, "c": 2})
    assert out == {"a": {"x": 1, "y": [3]}, "b": 1, "c": 2}
    assert base["a"]["y"] == [1, 2]  # input untouched


def test_defaults_chain_resolves_in_order(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "run: {seed: 1, name: a}\nllm: {model: m-a}\n")
    write(tmp_path / "b.yaml", "run: {seed: 2}\n")
    child = write(tmp_path / "c.yaml", "defaults: [a.yaml, b.yaml]\nrun: {name: c}\n")
    data = load_yaml_with_defaults(child)
    assert data == {"run": {"seed": 2, "name": "c"}, "llm": {"model": "m-a"}}


def test_defaults_cycle_is_detected(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "defaults: [b.yaml]\n")
    write(tmp_path / "b.yaml", "defaults: [a.yaml]\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_yaml_with_defaults(tmp_path / "a.yaml")


@pytest.mark.parametrize(
    ("item", "keys", "value"),
    [
        ("train.lr=1e-5", ["train", "lr"], 1e-5),
        ("a.b=[1, 2]", ["a", "b"], [1, 2]),
        ("x=null", ["x"], None),
        ("name=hello world", ["name"], "hello world"),
        ("flag=true", ["flag"], True),
    ],
)
def test_parse_override(item: str, keys: list[str], value: object) -> None:
    assert parse_override(item) == (keys, value)


def test_override_creates_intermediate_nodes_and_rejects_bad_paths() -> None:
    assert apply_overrides({}, ["a.b.c=3"]) == {"a": {"b": {"c": 3}}}
    with pytest.raises(ConfigError):
        apply_overrides({"a": 1}, ["a.b=2"])
    with pytest.raises(ConfigError):
        parse_override("no-equals-sign")


def test_schema_forbids_unknown_keys(tmp_path: Path) -> None:
    p = write(tmp_path / "c.yaml", "run: {seed: 3, sed: 4}\n")
    with pytest.raises(ConfigError, match="sed"):
        load_config(p, ExperimentConfig)


def test_load_config_validates_and_round_trips(tmp_path: Path) -> None:
    p = write(tmp_path / "c.yaml", "run: {seed: 3}\nllm: {backend: mock}\n")
    cfg = load_config(p, ExperimentConfig, ["cost.budget_usd=2.5"])
    assert cfg.run.seed == 3 and cfg.cost.budget_usd == 2.5
    again = ExperimentConfig.model_validate(__import__("yaml").safe_load(dump_yaml(cfg)))
    assert again == cfg


def test_repo_configs_are_valid() -> None:
    """Every core config in the repository loads against its schema."""
    from csia.core.demo import TinyLMConfig

    root = Path(__file__).resolve().parents[3] / "configs" / "core"
    cfg = load_config(root / "tiny_lm_smoke.yaml", TinyLMConfig)
    assert cfg.run.scale == "smoke"
    load_config(root / "llm_mock.yaml", ExperimentConfig)
    load_config(root / "llm_anthropic.yaml", ExperimentConfig)
