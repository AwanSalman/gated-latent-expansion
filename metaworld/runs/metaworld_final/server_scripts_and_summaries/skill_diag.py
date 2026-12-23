"""Train + evaluate one skill model with config overrides (diagnostics; seed-0 base of runs/metaworld_r1).
usage: skill_diag.py <name> <task|keepout> <method> [key=value ...]"""
import json, os, sys
sys.path.insert(0, "/home/salman/dgn_metaworld")
os.chdir("/home/salman/dgn_metaworld")
from gle.config import load_config, save_config
from gle.evaluate import evaluate
from gle.train import train_skill
name, task, method, *ov = sys.argv[1:]
base_ov = ["run_dir=runs/metaworld_r1", "train_base.lam_kl=0.03", "train_base.r1_gamma=10",
           "train_skill.lam_kl=0.03", "train_skill.r1_gamma=10"]
cfg = load_config("configs/metaworld.yaml", base_ov + ov)
base = "runs/metaworld_r1/seed0/base/model.pt"
out = f"runs/sweep_skill/{name}/{method}/{task}"
kind = "modifier" if task == cfg.tasks.modifier.name else "task"
if not os.path.exists(os.path.join(out, "model.pt")):
    save_config(cfg, os.path.join(out, "config.yaml"))
    train_skill(cfg, base, task, kind, method, out, None, 0)
r = evaluate(os.path.join(out, "model.pt"), skip_old=True)
json.dump(r, open(os.path.join(out, "results.json"), "w"), indent=1)
key = "new_task" if kind == "task" else "modifier"
summ = {t: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()
            if k in ("success", "success_no_entry", "entry_rate", "base_entry_rate", "deviation", "coverage", "consistency")}
        for t, d in r[key].items()}
print("RESULT", name, method, task, json.dumps(summ))
