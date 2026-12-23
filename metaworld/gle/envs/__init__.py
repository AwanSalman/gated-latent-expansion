from __future__ import annotations


def make_env(cfg, task: str):
    """Build a TaskEnv for the configured domain."""
    if cfg.domain == "toy":
        from .toy import ToyEnv
        return ToyEnv(task, cfg.env)
    if cfg.domain == "metaworld":
        from .metaworld_env import MetaWorldEnv
        return MetaWorldEnv(task, cfg.env)
    raise ValueError(f"unknown domain {cfg.domain}")
