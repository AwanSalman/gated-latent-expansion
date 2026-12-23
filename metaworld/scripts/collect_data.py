"""Collect scripted-expert demos.

  python scripts/collect_data.py --config configs/toy.yaml
  python scripts/collect_data.py --config configs/metaworld.yaml --which base new --tasks push hammer
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gle.config import load_config, save_config  # noqa: E402
from gle.data.collect import collect_all  # noqa: E402
from gle.utils import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--which", nargs="+", default=["base", "new", "modifier"])
    ap.add_argument("--tasks", nargs="*", default=None, help="restrict to these tasks")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    stats = collect_all(cfg, a.which, a.tasks)
    save_config(cfg, os.path.join(cfg.data_dir, "config.yaml"))
    old = {}
    p = os.path.join(cfg.data_dir, "stats.json")
    if os.path.exists(p):
        import json
        old = json.load(open(p))
    old.update(stats)
    save_json(old, p)


if __name__ == "__main__":
    main()
