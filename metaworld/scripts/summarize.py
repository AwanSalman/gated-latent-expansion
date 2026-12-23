"""Collect results.json files under a run dir into one table (mean ± std over seeds).

  python scripts/summarize.py runs/toy            -> prints a table, writes runs/toy/summary.csv
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def rows_from(path, root):
    r = json.load(open(path))
    rel = os.path.relpath(os.path.dirname(path), root).split(os.sep)
    seed, model = rel[0], "/".join(rel[1:])
    out = []
    base = {"model": model, "seed": seed}
    if "old_success_mean" in r:
        out.append({**base, "eval": "old_tasks", "success": r["old_success_mean"]})
    for t, v in r.get("new_task", {}).items():
        out.append({**base, "eval": f"new:{t}", "success": v["success"],
                    "coverage": v.get("coverage"), "consistency": v.get("consistency")})
    for t, v in r.get("modifier", {}).items():
        out.append({**base, "eval": f"keepout:{t}", "success": v["success"],
                    "success_no_entry": v["success_no_entry"], "entry_rate": v["entry_rate"],
                    "base_entry_rate": v["base_entry_rate"], "deviation": v["deviation"],
                    "coverage": v.get("coverage"), "consistency": v.get("consistency")})
    return out


def main():
    root = sys.argv[1]
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "seed*", "**", "results.json"), recursive=True)):
        rows += rows_from(p, root)
    if not rows:
        print("no results.json found")
        return
    metrics = ["success", "success_no_entry", "entry_rate", "base_entry_rate", "deviation",
               "coverage", "consistency"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["eval"])].append(r)
    table = []
    for (model, ev), rs in sorted(groups.items()):
        line = {"model": model, "eval": ev, "n_seeds": len(rs)}
        for m in metrics:
            v = [x[m] for x in rs if x.get(m) is not None]
            if v:
                line[m] = f"{np.mean(v):.3f} ± {np.std(v):.3f}"
        table.append(line)
    out = os.path.join(root, "summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "eval", "n_seeds"] + metrics)
        w.writeheader()
        w.writerows(table)
    for line in table:
        print(" | ".join(f"{k}={v}" for k, v in line.items()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
