"""Evaluation plug-in: python -m rgb_cube.benchmark evaluate --policy rgb_baselines.policy:build --checkpoint SPEC.json

SPEC is a JSON file (paths relative to the repository root):
  {"mode": "shared_generator", "skill": ckpt, "skill_base": base}
      Old task through the fine-tuned shared generator: frozen base vision on the unmarked
      RGB, the skill's fine-tuned generator, and the evaluator's base latent (no skill input).
  {"mode": "skill", "skill": ckpt, "skill_base": base, "backbone_from": ckpt2, "backbone_base": base2}
      The skill with its generator replaced by a later run's fine-tuned generator
      (sequential fine-tuning: the earlier skill after the later one was learned).
Models load once per worker process; only latents and recurrent state reset per episode.
"""
import json

import numpy as np
import torch

_CACHE = {}


def _skill(path, base_path, device):
    from visual_latent16.models import load_base, load_skill
    key = ("skill", path, base_path, device)
    if key not in _CACHE:
        base, _ = load_base(base_path, device)
        skill, _ = load_skill(path, base, device)
        _CACHE[key] = skill.eval().requires_grad_(False)
    return _CACHE[key]


class SharedGenerator:
    def __init__(self, spec, device, base_z):
        from visual_latent16.models import load_base
        key = ("shared", spec["skill"], spec["skill_base"], device)
        if key not in _CACHE:
            base, _ = load_base(spec["skill_base"], device)
            skill = _skill(spec["skill"], spec["skill_base"], device)
            if skill.actor.active_backbone is None:
                raise ValueError("shared_generator needs a fine-tuned skill checkpoint")
            _CACHE[key] = base.eval().requires_grad_(False), skill.actor.active_backbone.eval()
        self.base, self.generator = _CACHE[key]
        self.device = device
        self.bz = torch.as_tensor(base_z, dtype=torch.float32, device=device).reshape(1, 16)
        self.hidden = None

    def predict(self, base_rgb, own_rgb):
        with torch.no_grad():
            rgb = torch.as_tensor(base_rgb, device=self.device)[None, None]
            visual, self.hidden = self.base.vision(rgb, self.hidden)
            actions = self.generator(visual[:, 0], self.bz)
        result = actions[0].cpu().numpy()
        result[:, 4] = np.where(result[:, 4] >= 0, 1., -1.)
        return result


class Skill:
    def __init__(self, spec, task, device, base_z, skill_z):
        from visual_latent16.policy import Agent
        key = ("agent", json.dumps(spec, sort_keys=True), task, device)
        if key not in _CACHE:
            agent = Agent(spec["skill_base"], case=task, base_z=base_z, private_z=skill_z, device=device,
                          **{task: spec["skill"]})
            if spec.get("backbone_from"):
                later = _skill(spec["backbone_from"], spec["backbone_base"], device)
                if agent.skill.actor.active_backbone is None or later.actor.active_backbone is None:
                    raise ValueError("Backbone replacement needs two fine-tuned skill checkpoints")
                agent.skill.actor.active_backbone.load_state_dict(later.actor.active_backbone.state_dict())
            _CACHE[key] = agent
        self.agent = agent = _CACHE[key]
        agent.bz = torch.as_tensor(base_z, dtype=torch.float32, device=device).reshape(1, 16)
        agent.code = torch.as_tensor(skill_z, dtype=torch.float32, device=device).reshape(1, -1)
        agent.base_hidden = agent.skill_hidden = None
        self.task = task

    def predict(self, base_rgb, own_rgb):
        return self.agent.predict(base_rgb, **{f"{self.task}_rgb": own_rgb})


def build(*, task, base, checkpoint, device, base_z, skill_z):
    spec = json.loads(open(checkpoint).read())
    if spec["mode"] == "shared_generator":
        return SharedGenerator(spec, device, base_z)
    if spec["mode"] == "skill":
        return Skill(spec, task, device, base_z, skill_z)
    raise ValueError(f"Unknown mode {spec['mode']}")
