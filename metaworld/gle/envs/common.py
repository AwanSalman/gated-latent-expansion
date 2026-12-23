"""Shared env interface, via-point experts, keep-out zone placement, mode classification.

Both domains (2D toy, Meta-World) expose the same small interface so data collection,
rollouts and metrics are domain-agnostic:

    env.reset(seed) -> obs                 deterministic given seed
    env.step(action) -> obs, info          info has "success" and "in_zone"
    env.state(obs) -> np.ndarray           model input s
    env.ee_pos(obs) -> np.ndarray          end-effector / robot position (2D or 3D)
    env.approach_target(obs) -> np.ndarray first target of the task (for via-points / modes)
    env.base_policy(obs) -> action         scripted expert (no via-point)
    env.move_action(obs, target) -> action move toward a point (gripper open)
    env.set_zone(center, radius) / env.zone / env.splus()
"""
from __future__ import annotations

import numpy as np


class TaskEnv:
    state_dim: int
    action_dim: int
    pos_dim: int  # 2 (toy) or 3 (Meta-World)
    splus_dim: int  # zone center + radius
    max_steps: int
    pad_last_dims: tuple = ()  # action dims padded with their last value (e.g. gripper)

    def __init__(self):
        self.zone = None  # np.array([*center, radius]) or None

    def set_zone(self, center, radius):
        self.zone = np.concatenate([np.asarray(center, dtype=np.float64), [float(radius)]])

    def clear_zone(self):
        self.zone = None

    def splus(self) -> np.ndarray:
        if self.zone is None:
            return np.zeros(self.splus_dim, dtype=np.float32)
        return self.zone.astype(np.float32)

    def in_zone(self, obs) -> bool:
        if self.zone is None:
            return False
        p = self.ee_pos(obs)
        return bool(np.linalg.norm(p - self.zone[:-1]) < self.zone[-1])


def _unit(v, eps=1e-8):
    n = np.linalg.norm(v)
    return v / n if n > eps else np.zeros_like(v)


def lateral_dir(start, target):
    """Unit vector perpendicular (in the xy plane) to the start->target direction."""
    d = _unit(np.asarray(target[:2]) - np.asarray(start[:2]))
    perp = np.array([-d[1], d[0]])
    if len(start) == 3:
        perp = np.array([perp[0], perp[1], 0.0])
    return perp


class ViaExpert:
    """Visit a list of via-points first, then hand over to the scripted expert."""

    def __init__(self, env: TaskEnv, vias, reach_tol, max_via_steps, noise_std=0.0, rng=None):
        self.env = env
        if vias is None:
            vias = []
        elif isinstance(vias, np.ndarray) and vias.ndim == 1:
            vias = [vias]
        self.vias = [np.asarray(v, dtype=np.float64) for v in vias]
        self.reach_tol = reach_tol
        self.max_via_steps = max_via_steps  # total budget for the via phase
        self.noise_std = noise_std
        self.rng = rng or np.random.default_rng()
        self.t = 0
        self.k = 0  # index of the current via-point

    @property
    def via_done(self):
        return self.k >= len(self.vias)

    def __call__(self, obs):
        while not self.via_done and (
                np.linalg.norm(self.env.ee_pos(obs) - self.vias[self.k]) < self.reach_tol
                or self.t >= self.max_via_steps):
            self.k += 1
        a = self.env.base_policy(obs) if self.via_done else self.env.move_action(obs, self.vias[self.k])
        a = np.array(a, dtype=np.float64)
        if self.noise_std > 0:
            n = self.rng.normal(0, self.noise_std, size=a.shape)
            for d in self.env.pad_last_dims:  # keep gripper commands clean
                n[d] = 0.0
            a = a + n
        self.t += 1
        return np.clip(a, -1.0, 1.0)


def run_policy(env: TaskEnv, policy, obs, max_steps, stop_after_success=None):
    """Roll a per-step policy. Returns dict of arrays + flags."""
    obs_l, act_l, ee_l = [obs], [], [env.ee_pos(obs)]
    success, entered, succ_t = False, False, None
    for t in range(max_steps):
        a = policy(obs)
        obs, info = env.step(a)
        act_l.append(a)
        obs_l.append(obs)
        ee_l.append(env.ee_pos(obs))
        entered |= bool(info.get("in_zone", False))
        if info["success"] and not success:
            success, succ_t = True, t
        if success and stop_after_success is not None and t - succ_t >= stop_after_success:
            break
    return dict(obs=np.array(obs_l[:-1]), actions=np.array(act_l), ee=np.array(ee_l),
                success=success, entered_zone=entered, success_t=succ_t)


def direct_path(env: TaskEnv, seed: int, approach_only: bool, approach_tol: float):
    """Run the scripted expert (no via-point) from this seed.

    Returns (success, ee path, approach part of the path). The approach part ends the
    first time the end effector gets within approach_tol of the task's approach target.
    """
    env.clear_zone()
    obs = env.reset(seed)
    tgt = env.approach_target(obs)
    roll = run_policy(env, env.base_policy, obs, env.max_steps, stop_after_success=0)
    ee = roll["ee"]
    app = ee
    if approach_only:
        near = np.where(np.linalg.norm(ee - tgt, axis=1) < approach_tol)[0]
        if len(near):
            app = ee[: near[0] + 1]
    return roll["success"], ee, app


def point_at_fraction(path: np.ndarray, frac: float, xy_only: bool = True):
    """Point at a fraction of the path length (xy length by default, so that in 3D the
    point lands on horizontal travel rather than on a vertical drop)."""
    d = np.diff(path, axis=0)
    seg = np.linalg.norm(d[:, :2] if xy_only else d, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    i = int(np.searchsorted(cum, frac * cum[-1]))
    return path[min(i, len(path) - 1)], cum[-1]


def make_via(env: TaskEnv, obs, side: int, height: float, vcfg, rng, zone=None, path=None):
    """Via-point(s) for a demo. side in {-1,+1}; height offset (3D only).

    Without a zone: one point at fraction U[frac_min, frac_max] along the expert's direct
    approach path (or the straight start->target line if no path is given), shifted
    sideways by U[lateral_min, lateral_max].
    With a zone: three points around the zone on the chosen side (before, beside, after),
    at distance radius + U[zone_margin_min, zone_margin_max] from the center.
    """
    start = env.ee_pos(obs)
    if zone is not None:
        center, r = zone[:-1], zone[-1]
        perp = lateral_dir(start, center)
        fwd = _unit(center - start)
        if env.pos_dim == 3:
            fwd = _unit(np.array([fwd[0], fwd[1], 0.0]))
        R = r + rng.uniform(vcfg.zone_margin_min, vcfg.zone_margin_max)
        k = 0.75
        vias = [center - k * R * fwd + side * k * R * perp,
                center + side * R * perp,
                center + k * R * fwd + side * k * R * perp]
    else:
        tgt = env.approach_target(obs)
        perp = lateral_dir(start, tgt)
        frac = rng.uniform(vcfg.frac_min, vcfg.frac_max)
        if path is not None and vcfg.get("on_path", True):
            base, _ = point_at_fraction(path, frac)
        else:
            base = start + frac * (tgt - start)
        lat = rng.uniform(vcfg.lateral_min, vcfg.lateral_max)
        vias = [base + side * lat * perp]
    if env.pos_dim == 3:
        vias = [v + np.array([0.0, 0.0, height]) for v in vias]
    return vias


def place_zone(env: TaskEnv, seed: int, zcfg, rng, path_info=None):
    """Put a keep-out zone on the expert's direct path (no via-point).

    Takes the point at fraction U[path_frac_min, path_frac_max] of the approach part
    of the expert's path. Returns the zone vector, or None if the direct run failed,
    the path is too short, or the zone would cover the start / target / final position.
    """
    if path_info is None:
        path_info = direct_path(env, seed, zcfg.get("approach_only", True), zcfg.approach_tol)
    ok, ee, app = path_info
    if not ok:
        return None
    frac = rng.uniform(zcfg.path_frac_min, zcfg.path_frac_max)
    center, length = point_at_fraction(app, frac)
    if length < zcfg.min_path_len:
        return None
    radius = rng.uniform(zcfg.radius_min, zcfg.radius_max)
    obs = env.reset(seed)
    for p in (ee[0], ee[-1], env.approach_target(obs)):
        if np.linalg.norm(p - center) < radius + zcfg.clearance:
            return None
    return np.concatenate([center, [radius]])


# ----------------------------------------------------------------------------- modes

def lateral_mode(ee: np.ndarray, start, target, thresh: float, n_height: int = 1,
                 height_thresh: float = 0.0, along_max: float = 0.8):
    """Classify a path by which side of the straight start->target line it bulges to.

    Returns 2*height_idx + side_idx with side_idx in {0 (right), 1 (left)}, or -1 if
    the path stays within `thresh` of the line (no clear mode).
    """
    start = np.asarray(start)
    target = np.asarray(target)
    d = target[:2] - start[:2]
    L = np.linalg.norm(d)
    if L < 1e-6:
        return -1
    d = d / L
    perp = np.array([-d[1], d[0]])
    rel = ee[:, :2] - start[:2]
    along = rel @ d / L
    lat = rel @ perp
    sel = (along > 0.05) & (along < along_max)
    if not np.any(sel):
        return -1
    i = np.argmax(np.abs(lat * sel))
    if abs(lat[i]) < thresh:
        return -1
    side = 1 if lat[i] > 0 else 0
    h = 0
    if n_height > 1 and ee.shape[1] == 3:
        rise = ee[sel, 2].max() - start[2]
        h = 1 if rise > height_thresh else 0
    return h * 2 + side


def zone_side(ee: np.ndarray, start, zone):
    """Which side of the zone the path passes: 1 left, 0 right (w.r.t. start->center)."""
    center = zone[:-1]
    perp = lateral_dir(start, center)
    i = np.argmin(np.linalg.norm(ee - center, axis=1))
    return 1 if float((ee[i] - center) @ perp) > 0 else 0


def min_zone_clearance(ee: np.ndarray, zone):
    return float(np.min(np.linalg.norm(ee - zone[:-1], axis=1)) - zone[-1])
