"""Config loading: defaults.yaml <- domain yaml <- CLI overrides (key.sub=value)."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


class Cfg(dict):
    """dict with attribute access (recursive)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v

    def __setattr__(self, k, v):
        self[k] = v

    def __deepcopy__(self, memo):
        return to_cfg(copy.deepcopy(to_dict(self), memo))


def to_cfg(d):
    if isinstance(d, dict):
        return Cfg({k: to_cfg(v) for k, v in d.items()})
    if isinstance(d, list):
        return [to_cfg(v) for v in d]
    return d


def to_dict(d):
    if isinstance(d, dict):
        return {k: to_dict(v) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dict(v) for v in d]
    return d


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_override(s: str):
    if "=" not in s:
        raise ValueError(f"override must be key=value, got {s!r}")
    k, v = s.split("=", 1)
    return k.strip(), yaml.safe_load(v)


def set_by_path(d: dict, path: str, value: Any):
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def load_config(path: str, overrides: list[str] | None = None) -> Cfg:
    with open(os.path.join(CONFIG_DIR, "defaults.yaml")) as f:
        cfg = yaml.safe_load(f)
    if path:
        if not os.path.exists(path) and os.path.exists(os.path.join(CONFIG_DIR, path)):
            path = os.path.join(CONFIG_DIR, path)
        with open(path) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for o in overrides or []:
        k, v = parse_override(o)
        set_by_path(cfg, k, v)
    return to_cfg(cfg)


def save_config(cfg: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)
