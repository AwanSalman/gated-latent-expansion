"""Run the whole protocol of Sec. V for one domain. Skips anything already done
(model.pt / results.json exist), so it can be re-run after an interruption.

  python scripts/run_experiments.py --config configs/toy.yaml
  python scripts/run_experiments.py --config configs/metaworld.yaml --seeds 0 --stages base new

Layout: <run_dir>/seed<k>/
  base/                                base model
  {ours,no_zk,scratch}/<task>/         each new task, independently
  {finetune,replay}/<task>/            sequential over cfg.tasks.new (each starts from the previous)
  {ours,no_zk}/<modifier>/             keep-out modifier
  sweep/<method>/<task>_n<N>/          success vs number of demos
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gle.config import load_config, save_config  # noqa: E402
from gle.evaluate import evaluate  # noqa: E402
from gle.train import train_base, train_skill  # noqa: E402
from gle.utils import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--stages", nargs="*", default=["base", "new", "seq", "modifier", "sweep", "eval"])
    ap.add_argument("--sweep_methods", nargs="*", default=["ours", "scratch"])
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    seeds = a.seeds if a.seeds is not None else list(cfg.eval.seeds)
    to_eval = []

    def run(out, fn):
        path = os.path.join(out, "model.pt")
        if not os.path.exists(path):
            save_config(cfg, os.path.join(out, "config.yaml"))
            fn()
        to_eval.append(path)
        return path

    for seed in seeds:
        R = os.path.join(cfg.run_dir, f"seed{seed}")
        base = os.path.join(R, "base", "model.pt")
        if "base" in a.stages:
            run(os.path.join(R, "base"), lambda: train_base(cfg, os.path.join(R, "base"), seed))
        if not os.path.exists(base):
            print(f"no base model for seed {seed}; run the base stage first")
            continue
        if "new" in a.stages:
            for task in cfg.tasks.new:
                for m in ("ours", "no_zk", "scratch"):
                    out = os.path.join(R, m, task)
                    run(out, lambda: train_skill(cfg, base, task, "task", m, out, None, seed))
        if "seq" in a.stages:
            for m in ("finetune", "replay"):
                prev = base
                for task in cfg.tasks.new:
                    out = os.path.join(R, m, task)
                    prev = run(out, lambda: train_skill(cfg, prev, task, "task", m, out, None, seed))
        if "modifier" in a.stages:
            name = cfg.tasks.modifier.name
            for m in ("ours", "no_zk"):
                out = os.path.join(R, m, name)
                run(out, lambda: train_skill(cfg, base, name, "modifier", m, out, None, seed))
        if "sweep" in a.stages:
            for m in a.sweep_methods:
                for task in cfg.tasks.new:
                    for n in cfg.eval.demo_sweep:
                        if n > cfg.data.n_new:
                            continue
                        out = os.path.join(R, "sweep", m, f"{task}_n{n}")
                        init = base
                        run(out, lambda: train_skill(cfg, init, task, "task", m, out, n, seed))

    if "eval" in a.stages:
        for path in to_eval:
            res_path = os.path.join(os.path.dirname(path), "results.json")
            if os.path.exists(res_path):
                continue
            print(f"[eval] {path}", flush=True)
            # old tasks are untouched by our add-ons, but we still measure them
            save_json(evaluate(path), res_path)


if __name__ == "__main__":
    main()
