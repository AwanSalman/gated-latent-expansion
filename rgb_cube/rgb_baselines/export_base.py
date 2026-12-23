"""Write a base checkpoint whose action generator is the fine-tuned generator of a skill run.

Used for sequential fine-tuning: the next skill starts from (and keeps as its reference) this generator.
    python -m rgb_baselines.export_base --skill runs/ft_waypoint/inference.pt --base models/base.pt --out runs/ft_waypoint/base_after.pt
"""
import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skill", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="The base the skill was trained from")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    skill = torch.load(args.skill, map_location="cpu", weights_only=False)
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    prefix = "actor.active_backbone."
    generator = {k[len(prefix):]: v for k, v in skill["model"].items() if k.startswith(prefix)}
    if not generator:
        raise SystemExit("The skill checkpoint has no fine-tuned generator (train it with --method finetune)")
    keys = [k for k in base["model"] if k.startswith("generator.")]
    if sorted(k[len("generator."):] for k in keys) != sorted(generator):
        raise SystemExit("Generator parameter names differ between the skill and the base")
    for k in keys:
        base["model"][k] = generator[k[len("generator."):]].clone()
    base.setdefault("info", {})["generator_from_finetuned_skill"] = str(args.skill)
    torch.save(base, args.out)
    print(f"wrote {args.out} ({len(keys)} generator tensors)")


if __name__ == "__main__":
    main()
