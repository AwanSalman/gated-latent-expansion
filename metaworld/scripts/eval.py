"""Evaluate a checkpoint; writes results.json next to it.

  python scripts/eval.py runs/toy/seed0/ours/circle/model.pt
  python scripts/eval.py runs/toy/seed0/base/model.pt --n_runs 20
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gle.config import load_config  # noqa: E402
from gle.evaluate import evaluate  # noqa: E402
from gle.utils import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n_runs", type=int, default=None)
    ap.add_argument("--skip_old", action="store_true", help="skip old-task evaluation")
    ap.add_argument("--no_consistency", action="store_true")
    ap.add_argument("--config", default=None, help="use this config instead of the one in the ckpt")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set) if a.config else None
    res = evaluate(a.ckpt, cfg, a.n_runs, a.skip_old, not a.no_consistency,
                   overrides=None if a.config else a.set)
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "results.json")
    save_json(res, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
