"""Waypoint checkpoint selection. Used by run_wpsel.sh.

  python rgb_baselines/wpsel.py jobs     -> test-evaluation jobs for the selected steps (one per line)
  python rgb_baselines/wpsel.py summary  -> selection table, determinism check, 3-seed means

Selection: highest success on 128 development resets (disjoint from the test panels); ties -> later step.
Step 3000 reuses the existing final-step test results (the retrained step 3000 must equal the old final
checkpoint; checked below).
"""
import json, sys
from pathlib import Path
from statistics import mean, stdev

import torch

ROOT = Path.home() / "dgn_rgb"
B = ROOT / "runs/baselines"
R = B / "wpsel"
STEPS = (1000, 2000, 3000)
METHODS = ("ours", "tail", "finetune", "replay", "dormctx")
SHARED = ("finetune", "replay")  # methods whose base task must be re-measured


def old_run(m, s):
    """Existing final-step run dir, test eval dir and base-after eval dir."""
    if m == "dormctx":
        if s == 0:
            return B / "dorm/dormctx_a1_waypoint", B / "dorm/eval/dormctx_a1_waypoint", None
        return B / f"dorm2/dormctx_a1_waypoint_s{s}", B / f"dorm2/eval/dormctx_a1_waypoint_s{s}", None
    if s == 0:
        short = {"finetune": "ft"}.get(m, m)
        return (B / f"{short}_waypoint", B / f"eval/{short}_waypoint",
                B / f"eval/{short}_waypoint_base" if m in SHARED else None)
    return (B / f"seeds/{m}_waypoint_s{s}", B / f"seeds/eval/{m}_waypoint_s{s}",
            B / f"seeds/eval/{m}_waypoint_s{s}_base" if m in SHARED else None)


def succ(d):
    p = Path(d) / "summary.json"
    return json.loads(p.read_text())["successes"] if p.exists() else None


def selected(name):
    devs = {st: succ(R / "dev" / f"{name}_step{st}") for st in STEPS}
    if any(v is None for v in devs.values()):
        return None, devs
    return max(STEPS, key=lambda st: (devs[st], st)), devs


def jobs():
    for m in METHODS:
        for s in (0, 1, 2):
            name = f"{m}_s{s}"
            sel, _ = selected(name)
            if sel is None or sel == STEPS[-1]:
                continue
            ckpt = R / name / f"step_{sel:06d}.pt"
            out = R / "eval" / f"{name}_step{sel}"
            print(f"{out} --task waypoint --base models/base.pt --checkpoint {ckpt}")
            if m in SHARED:
                spec = R / "specs" / f"{name}_step{sel}_base.json"
                spec.write_text(json.dumps(dict(mode="shared_generator", skill=str(ckpt), skill_base="models/base.pt")))
                print(f"{R / 'eval' / f'{name}_step{sel}_base'} --task base --base models/base.pt "
                      f"--policy rgb_baselines.policy:build --checkpoint {spec}")


def same_weights(a, b):
    """True if every tensor of the two checkpoints is identical."""
    def tensors(obj, prefix=""):
        if torch.is_tensor(obj):
            yield prefix, obj
        elif isinstance(obj, dict):
            for k, v in obj.items():
                yield from tensors(v, f"{prefix}/{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from tensors(v, f"{prefix}/{i}")
    x = dict(tensors(torch.load(a, map_location="cpu", weights_only=False)))
    y = dict(tensors(torch.load(b, map_location="cpu", weights_only=False)))
    keys = [k for k in x if k in y and "optim" not in k.lower()]
    return len(keys) > 0 and all(torch.equal(x[k], y[k]) for k in keys), len(keys)


def summary():
    print("Waypoint checkpoint selection on 128 development resets (64101101+, latent 71101), test /256.")
    print(f"{'run':12s} {'dev 1000/2000/3000':20s} sel   test final  test sel  base final  base sel  step3000==old")
    table = {}
    for m in METHODS:
        for s in (0, 1, 2):
            name = f"{m}_s{s}"
            sel, devs = selected(name)
            old, old_test, old_base = old_run(m, s)
            final = succ(old_test)
            test = final if sel == 3000 else succ(R / "eval" / f"{name}_step{sel}")
            bfin = succ(old_base) if old_base else None
            bsel = bfin if sel == 3000 else (succ(R / "eval" / f"{name}_step{sel}_base") if old_base else None)
            new_ck, old_ck = R / name / "step_003000.pt", old / "step_003000.pt"
            check = same_weights(new_ck, old_ck) if new_ck.exists() and old_ck.exists() else ("n/a", 0)
            table[name] = (final, test, bfin, bsel)
            dv = "/".join(str(devs[st]) for st in STEPS)
            print(f"{name:12s} {dv:20s} {sel!s:5s} {final!s:>10s} {test!s:>9s} {bfin!s:>10s} {bsel!s:>9s}  "
                  f"{check[0]} ({check[1]} tensors)")
    print()

    def ms(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "-"
        return f"{mean(vals):.1f}" + (f" ({stdev(vals):.1f})" if len(vals) > 1 else "") + \
            f" = {100 * mean(vals) / 256:.1f}%"
    print(f"{'method':9s} {'final':22s} {'selected':22s} {'base final':22s} {'base selected':22s}")
    for m in METHODS:
        rows = [table[f"{m}_s{s}"] for s in (0, 1, 2)]
        cols = [ms([r[i] for r in rows]) for i in range(4)]
        print(f"{m:9s} " + " ".join(f"{c:22s}" for c in cols))


if __name__ == "__main__":
    {"jobs": jobs, "summary": summary}[sys.argv[1]]()
