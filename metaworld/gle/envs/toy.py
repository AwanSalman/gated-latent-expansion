"""2D toy domain: a point robot that reaches and pushes.

State s = [robot_xy, object_xy, goal_xy] (6-D). Action = 2-D velocity in [-1, 1],
scaled by `step_size` per step.

Tasks
  reach   go to the goal                                  (base)
  push    push the object (disc) to the goal              (base)
  circle  go once around a target, CW or CCW              (new task; target in goal slot)
Modifier
  keep-out disc on the direct path (for reach / push); s+ = [cx, cy, r]

Multimodality
  reach/push: a via-point left or right of the straight path (labels from the path)
  circle:     direction of travel (CW / CCW)
"""
from __future__ import annotations

import numpy as np

from .common import TaskEnv, lateral_mode, zone_side

BASE_TASKS = ["reach", "push"]
NEW_TASKS = ["circle"]


class ToyEnv(TaskEnv):
    state_dim = 6
    action_dim = 2
    pos_dim = 2
    splus_dim = 3
    pad_last_dims = ()

    def __init__(self, task: str, cfg):
        super().__init__()
        assert task in BASE_TASKS + NEW_TASKS, task
        self.task = task
        self.c = cfg
        self.max_steps = cfg.max_steps
        self.uses_via = task in ("reach", "push")
        self.expert_side = 1  # circle direction for the expert (+1 CCW, -1 CW)

    # ------------------------------------------------------------------ core
    def reset(self, seed: int):
        rng = np.random.default_rng(seed)
        c = self.c
        for _ in range(1000):
            robot = rng.uniform(-0.8, 0.8, 2)
            obj = rng.uniform(-0.5, 0.5, 2)
            goal = rng.uniform(-0.6, 0.6, 2)
            if self.task == "reach":
                ok = np.linalg.norm(goal - robot) > c.min_dist
            elif self.task == "push":
                ok = (c.push_min_dist < np.linalg.norm(goal - obj) < c.push_max_dist
                      and np.linalg.norm(robot - obj) > c.min_dist * 0.7)
            else:  # circle: goal slot holds the target
                goal = rng.uniform(-0.45, 0.45, 2)
                ok = np.linalg.norm(robot - goal) > c.circle_radius + 0.2
            if ok:
                break
        self.robot, self.obj, self.goal = robot, obj, goal
        self.t = 0
        self.winding = 0.0
        self.prev_angle = None
        self.inner_violation = False
        self.push_phase = False
        self.circling = False
        return self._obs()

    def _obs(self):
        return np.concatenate([self.robot, self.obj, self.goal]).astype(np.float64)

    def step(self, a):
        c = self.c
        a = np.clip(np.asarray(a, dtype=np.float64), -1, 1)
        self.robot = np.clip(self.robot + a * c.step_size, -1, 1)
        if self.task == "push":
            d = self.obj - self.robot
            n = np.linalg.norm(d)
            if n < c.contact_radius:
                self.obj = self.robot + (d / max(n, 1e-6)) * c.contact_radius
                self.obj = np.clip(self.obj, -1, 1)
        if self.task == "circle":
            d = self.robot - self.goal
            r = np.linalg.norm(d)
            if r < c.circle_inner:
                self.inner_violation = True
            ang = np.arctan2(d[1], d[0])
            if self.prev_angle is not None and r < c.circle_outer:
                da = (ang - self.prev_angle + np.pi) % (2 * np.pi) - np.pi
                self.winding += da
            self.prev_angle = ang
        self.t += 1
        obs = self._obs()
        return obs, {"success": self._success(), "in_zone": self.in_zone(obs)}

    def _success(self):
        c = self.c
        if self.task == "reach":
            return bool(np.linalg.norm(self.robot - self.goal) < c.reach_tol)
        if self.task == "push":
            return bool(np.linalg.norm(self.obj - self.goal) < c.push_tol)
        return bool(abs(self.winding) >= 2 * np.pi and not self.inner_violation)

    # ------------------------------------------------------------- accessors
    def state(self, obs):
        return np.asarray(obs, dtype=np.float32)

    def ee_pos(self, obs):
        return np.asarray(obs[:2], dtype=np.float64)

    def approach_target(self, obs):
        if self.task == "push":
            return np.asarray(obs[2:4])
        return np.asarray(obs[4:6])

    def move_action(self, obs, target):
        v = (np.asarray(target) - obs[:2]) / self.c.step_size
        m = np.abs(v).max()
        return v / m if m > 1 else v  # keep the direction (no per-axis clipping)

    # --------------------------------------------------------------- experts
    def base_policy(self, obs):
        c = self.c
        robot, obj, goal = obs[:2], obs[2:4], obs[4:6]
        if self.task == "reach":
            return self.move_action(obs, goal)
        if self.task == "push":
            u = goal - obj
            u = u / max(np.linalg.norm(u), 1e-6)
            behind = obj - u * (c.contact_radius + 0.03)
            if self.push_phase and np.linalg.norm(robot - behind) > c.contact_radius + 0.08:
                self.push_phase = False
            if not self.push_phase and np.linalg.norm(robot - behind) < 0.04:
                self.push_phase = True
            if self.push_phase:
                return self.move_action(obs, obj + u * 0.08)
            # walk around the object without touching it:
            #   behind it -> go straight to `behind`
            #   beside it (|lateral| >= clear) -> go to a point beside-and-behind it
            #   in front and close -> step sideways first
            perp = np.array([-u[1], u[0]])
            rel = robot - obj
            along, lat = rel @ u, rel @ perp
            s = 1.0 if lat >= 0 else -1.0
            clear = c.contact_radius + 0.07
            if along < -c.contact_radius:
                return self.move_action(obs, behind)
            if abs(lat) >= clear - 0.005:
                return self.move_action(obs, obj + s * perp * clear - u * (c.contact_radius + 0.03))
            return self.move_action(obs, obj + s * perp * (clear + 0.02) + u * along)
        # circle
        R = c.circle_radius
        d = robot - goal
        r = np.linalg.norm(d)
        if not self.circling and abs(r - R) < 0.04:
            self.circling = True
        if not self.circling:
            return self.move_action(obs, goal + R * d / max(r, 1e-6))
        ang = np.arctan2(d[1], d[0]) + self.expert_side * c.step_size / R
        return self.move_action(obs, goal + R * np.array([np.cos(ang), np.sin(ang)]))

    # ----------------------------------------------------------------- modes
    def n_modes(self):
        return 2

    def classify_mode(self, ee, obs0):
        """Mode of a path: via side (reach/push), direction (circle), zone side (zone)."""
        start = obs0[:2]
        if self.zone is not None:
            return zone_side(ee, start, self.zone)
        if self.task == "circle":
            if abs(self.winding) < np.pi:
                return -1
            return 1 if self.winding > 0 else 0
        tgt = obs0[2:4] if self.task == "push" else obs0[4:6]
        return lateral_mode(ee, start, tgt, self.c.mode_thresh,
                            along_max=self.c.mode_along_max)

    def side_to_mode(self, side):
        return 1 if side > 0 else 0
