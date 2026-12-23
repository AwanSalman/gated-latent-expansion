"""Meta-World (v3, Farama) wrapper with the shared TaskEnv interface.

Obs (39-D): [hand xyz, gripper, obj1 pos(3) quat(4), obj2 pos(3) quat(4),
             previous frame (18), goal xyz (3)].  Goal is made observable.
Action (4-D): hand xyz delta in [-1, 1] (scaled by the env), gripper effort.
"""
from __future__ import annotations

import inspect
import warnings

import numpy as np

from .common import TaskEnv, lateral_mode, zone_side

MT10 = ["reach", "push", "pick-place", "door-open", "drawer-open", "drawer-close",
        "button-press-topdown", "peg-insert-side", "window-open", "window-close"]
NEW_TASKS = ["hammer", "push-wall", "faucet-close", "push-back"]

# state layouts (indices into the 39-D obs)
STATE_LAYOUTS = {
    # gripper, object and goal positions (proposal Sec. II)
    "positions": list(range(0, 7)) + list(range(11, 14)) + list(range(36, 39)),
    # current frame (incl. quaternions) + goal
    "current": list(range(0, 18)) + list(range(36, 39)),
    "full": list(range(39)),
}


def _policy_class(task: str):
    from metaworld import policies as P
    name = "Sawyer" + "".join(p.capitalize() for p in task.split("-")) + "V3Policy"
    name = name.replace("PegInsertSide", "PegInsertionSide")
    classes = dict(inspect.getmembers(P, inspect.isclass))
    if name not in classes:
        raise KeyError(f"no scripted policy {name} for task {task}")
    return classes[name]


class MetaWorldEnv(TaskEnv):
    action_dim = 4
    pos_dim = 3
    splus_dim = 4
    pad_last_dims = (3,)  # gripper: pad chunks with its last value

    def __init__(self, task: str, cfg):
        super().__init__()
        warnings.filterwarnings("ignore")
        from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE as ENVS
        self.task = task
        self.c = cfg
        self.max_steps = cfg.max_steps
        self.idx = STATE_LAYOUTS[cfg.state_layout]
        self.state_dim = len(self.idx)
        self.env = ENVS[f"{task}-v3-goal-observable"](seed=0)
        self.env._freeze_rand_vec = False
        self.env.seeded_rand_vec = True
        self.env.max_path_length = max(self.env.max_path_length, cfg.max_steps + 1)
        self.policy = _policy_class(task)()
        self.uses_via = True
        self.expert_side = 1

    def reset(self, seed: int):
        self.env.seed(int(seed))
        obs, _ = self.env.reset()
        self.t = 0
        return obs

    def step(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64), -1, 1)
        obs, _, _, _, info = self.env.step(a)
        self.t += 1
        return obs, {"success": bool(info["success"]), "in_zone": self.in_zone(obs)}

    def state(self, obs):
        return np.asarray(obs, dtype=np.float32)[self.idx]

    def ee_pos(self, obs):
        return np.asarray(obs[:3], dtype=np.float64)

    def approach_target(self, obs):
        if self.task.startswith("reach"):
            return np.asarray(obs[36:39])
        return np.asarray(obs[4:7])

    def move_action(self, obs, target):
        a = np.zeros(4)
        a[:3] = np.clip(self.c.move_gain * (np.asarray(target) - obs[:3]), -1, 1)
        a[3] = -1.0  # open gripper
        return a

    def base_policy(self, obs):
        # copy: some scripted policies modify the obs array in place
        return np.clip(self.policy.get_action(np.array(obs, copy=True)), -1, 1)

    def n_modes(self):
        return 2 * (2 if self.c.via.n_height_modes > 1 else 1)

    def classify_mode(self, ee, obs0):
        start = obs0[:3]
        if self.zone is not None:
            return zone_side(ee, start, self.zone)
        return lateral_mode(ee, start, self.approach_target(obs0), self.c.mode_thresh,
                            n_height=self.c.via.n_height_modes,
                            height_thresh=self.c.mode_height_thresh,
                            along_max=self.c.mode_along_max)

    def side_to_mode(self, side, height_idx=0):
        return height_idx * 2 + (1 if side > 0 else 0)
