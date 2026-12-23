"""Train the base model or one add-on / baseline.

  # base model on the base tasks
  python scripts/train.py base  --config configs/toy.yaml --out runs/toy/seed0/base
  # a new task with our method (or no_zk / finetune / replay / scratch)
  python scripts/train.py skill --config configs/toy.yaml --base runs/toy/seed0/base/model.pt \
      --name circle --method ours --out runs/toy/seed0/ours/circle
  # the keep-out modifier
  python scripts/train.py skill --config configs/toy.yaml --base runs/toy/seed0/base/model.pt \
      --name keepout --modifier --method ours --out runs/toy/seed0/ours/keepout
For finetune / replay, --base is the model to start from (base, or the previous finetuned one).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gle.config import load_config, save_config  # noqa: E402
from gle.train import train_base, train_skill  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["base", "skill"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", help="checkpoint to start from (skill)")
    ap.add_argument("--name", help="new task name, or modifier name")
    ap.add_argument("--modifier", action="store_true")
    ap.add_argument("--method", default="ours", choices=["ours", "no_zk", "finetune", "replay", "scratch"])
    ap.add_argument("--n_demos", type=int, default=None, help="use the first n demos (default: all)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    save_config(cfg, os.path.join(a.out, "config.yaml"))
    if a.what == "base":
        train_base(cfg, a.out, a.seed)
    else:
        train_skill(cfg, a.base, a.name, "modifier" if a.modifier else "task", a.method,
                    a.out, a.n_demos, a.seed)


if __name__ == "__main__":
    main()
