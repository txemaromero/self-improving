"""YAML loading with inheritance (``defaults:``) and dotted CLI overrides (``--set a.b=1``).

Semantics (docs/ARCHITECTURE.md §3.1):

* ``defaults: [a.yaml, b.yaml]`` at the top of a file is resolved first, in order, relative to the
  file's directory; the file's own keys are merged on top.
* Merging is deep for mappings; lists and scalars are replaced, never concatenated.
* An override ``a.b.c=<value>`` parses ``<value>`` as YAML (so ``1e-5`` is a float, ``[1,2]`` a list,
  ``null`` is None) and creates intermediate mappings when needed.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

DEFAULTS_KEY = "defaults"

M = TypeVar("M", bound=BaseModel)


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``1e-5`` / ``5E6`` as floats.

    PyYAML follows YAML 1.1, where a float needs a dot (``1.0e-5``); ``lr: 1e-5`` would otherwise be the
    *string* "1e-5". Hyperparameters are routinely written that way, so we accept YAML 1.2 floats.
    """


_FLOAT = re.compile(
    r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""",
    re.X,
)
_Loader.yaml_implicit_resolvers = {k: list(v) for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
for _first in "-+0123456789.":
    _Loader.yaml_implicit_resolvers.setdefault(_first, [])
    _Loader.yaml_implicit_resolvers[_first] = [
        (tag, rx) for tag, rx in _Loader.yaml_implicit_resolvers[_first] if tag != "tag:yaml.org,2002:float"
    ]
_Loader.add_implicit_resolver("tag:yaml.org,2002:float", _FLOAT, list("-+0123456789."))


def yaml_load(text: str) -> Any:
    """``yaml.safe_load`` with YAML-1.2-style scientific-notation floats."""
    return yaml.load(text, Loader=_Loader)


class ConfigError(ValueError):
    """Raised for malformed config files, cycles, bad overrides or schema violations."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` merged into ``base`` (mappings merge, the rest replaces)."""
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml_load(fh.read())
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"top level of {path} must be a mapping, got {type(data).__name__}")
    return data


def load_yaml_with_defaults(path: str | Path, _stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load ``path`` resolving its ``defaults:`` chain recursively."""
    p = Path(path).resolve()
    if p in _stack:
        chain = " -> ".join(str(s) for s in (*_stack, p))
        raise ConfigError(f"cycle in config defaults: {chain}")
    data = _read_yaml(p)
    defaults = data.pop(DEFAULTS_KEY, [])
    if isinstance(defaults, str):
        defaults = [defaults]
    if not isinstance(defaults, list) or not all(isinstance(d, str) for d in defaults):
        raise ConfigError(f"'{DEFAULTS_KEY}' in {p} must be a list of relative paths")
    merged: dict[str, Any] = {}
    for rel in defaults:
        merged = deep_merge(merged, load_yaml_with_defaults(p.parent / rel, (*_stack, p)))
    return deep_merge(merged, data)


def parse_override(item: str) -> tuple[list[str], Any]:
    """Parse ``a.b.c=value`` into (["a","b","c"], parsed_value)."""
    if "=" not in item:
        raise ConfigError(f"override must look like key.path=value, got {item!r}")
    key, raw = item.split("=", 1)
    parts = [k for k in key.strip().split(".") if k]
    if not parts:
        raise ConfigError(f"empty key in override {item!r}")
    try:
        value = yaml_load(raw) if raw.strip() != "" else ""
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse value in override {item!r}: {exc}") from exc
    return parts, value


def apply_overrides(data: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    out = copy.deepcopy(dict(data))
    for item in overrides:
        parts, value = parse_override(item)
        node: dict[str, Any] = out
        for part in parts[:-1]:
            child = node.get(part)
            if child is None:
                child = {}
                node[part] = child
            elif not isinstance(child, dict):
                raise ConfigError(f"override {item!r}: '{part}' is not a mapping")
            node = child
        node[parts[-1]] = value
    return out


def load_config(
    path: str | Path,
    schema: type[M],
    overrides: Iterable[str] = (),
) -> M:
    """Load, merge, override and validate a config file against a pydantic ``schema``."""
    raw = apply_overrides(load_yaml_with_defaults(path), overrides)
    try:
        return schema.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid config {path}:\n{exc}") from exc


def dump_yaml(model: BaseModel | Mapping[str, Any]) -> str:
    """Serialize a resolved config deterministically (used for ``config.resolved.yaml``)."""
    data = model.model_dump(mode="json") if isinstance(model, BaseModel) else dict(model)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
