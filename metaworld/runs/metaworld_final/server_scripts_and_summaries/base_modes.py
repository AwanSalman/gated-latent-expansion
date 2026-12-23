"""Does the base still use its latent z? For each MT10 task: mode coverage among successes
(random z per rollout) and consistency (fixed z -> same mode). Usage: base_modes.py <model.pt> <out.json>"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/home/salman/dgn_metaworld")
from gle.config import to_cfg
from gle.data.dataset import load_demos
from gle.envs import make_env
from gle.evaluate import Policy, eval_task, consistency, eval_seeds
from gle.train import load_ckpt

path, out_path = sys.argv[1], sys.argv[2]
ck = load_ckpt(path, torch.device("cpu"))
cfg = to_cfg(ck["cfg"]); cfg.data_dir = "/home/salman/dgn_metaworld/data/metaworld"
cfg.eval.n_fixed_z, cfg.eval.runs_per_z = 5, 6
meta, G = ck["meta"], ck["G"].eval()
rng = np.random.default_rng(7)
res = {}
for ti, t in enumerate(meta["tasks"]):
    env = make_env(cfg, t)
    pol = Policy(G, meta["stats"], torch.device("cpu"), c=ti)
    demo = load_demos(cfg.data_dir, "base", t)
    r = eval_task(env, pol, cfg, eval_seeds(cfg, 30, 300 + ti), rng, demo["modes"])
    r.update(consistency(env, pol, cfg, rng, eval_seeds(cfg, 1000, 400 + ti)))
    res[t] = {k: r.get(k) for k in ("success", "coverage", "mode_counts", "consistency")}
    print(t, res[t], flush=True)
res["_mean"] = {k: float(np.mean([v[k] for v in res.values() if v.get(k) is not None]))
                for k in ("success", "coverage", "consistency")}
print("MEAN", res["_mean"])
json.dump(res, open(out_path, "w"), indent=1)
