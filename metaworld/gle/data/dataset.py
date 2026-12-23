"""Load demo files and turn episodes into fixed-size chunk tensors for training.

For each episode, chunks start every `stride` steps (the replanning points). A chunk is
the next `horizon` actions; past the episode end it is padded with zeros (no motion),
except `pad_last_dims` (gripper), which keep their last value.
"""
from __future__ import annotations

import os

import numpy as np
import torch


def load_demos(data_dir, kind, task, n=None):
    path = os.path.join(data_dir, kind, f"{task}.npz")
    d = dict(np.load(path))
    if n is not None:
        if n > len(d["lengths"]):
            raise ValueError(f"{path} has {len(d['lengths'])} demos, asked for {n}")
        for k in ("states", "actions", "ee", "lengths", "splus", "modes", "intended", "seeds"):
            d[k] = d[k][:n]
    return d


def norm_stats(demo_list, normalize_actions=True):
    """Mean/std of states and actions over all valid steps of the given demo dicts."""
    S = np.concatenate([d["states"][i, :L] for d in demo_list for i, L in enumerate(d["lengths"])])
    A = np.concatenate([d["actions"][i, :L] for d in demo_list for i, L in enumerate(d["lengths"])])
    s_std = S.std(0)
    a_std = A.std(0)
    st = dict(s_mean=S.mean(0), s_std=np.where(s_std < 1e-6, 1.0, s_std),
              a_mean=A.mean(0), a_std=np.where(a_std < 1e-6, 1.0, a_std))
    if not normalize_actions:
        st["a_mean"], st["a_std"] = np.zeros_like(st["a_mean"]), np.ones_like(st["a_std"])
    return {k: v.astype(np.float32) for k, v in st.items()}


def episode_chunks(states, actions, length, H, stride, max_chunks, pad_last_dims):
    starts = list(range(0, int(length), stride))[:max_chunks]
    ad = actions.shape[1]
    S = np.stack([states[t] for t in starts])
    A = np.zeros((len(starts), H, ad), np.float32)
    for j, t in enumerate(starts):
        seg = actions[t:min(t + H, length)]
        A[j, :len(seg)] = seg
        for d in pad_last_dims:
            A[j, len(seg):, d] = actions[length - 1, d]
    return S, A


class Bank:
    """All chunks of a set of episodes as padded tensors on one device."""

    def __init__(self, demo_list, task_ids, stats, cfg, device):
        H, stride, cap = cfg.chunk.horizon, cfg.chunk.stride, cfg.chunk.max_chunks
        S_l, A_l, P_l, C_l, M_l = [], [], [], [], []
        for d, c in zip(demo_list, task_ids):
            pad = tuple(int(x) for x in d.get("pad_last_dims", []))
            for i, L in enumerate(d["lengths"]):
                S, A = episode_chunks(d["states"][i], d["actions"][i], L, H, stride, cap, pad)
                S_l.append((S - stats["s_mean"]) / stats["s_std"])
                A_l.append((A - stats["a_mean"]) / stats["a_std"])
                P_l.append(d["splus"][i])
                C_l.append(c)
                M_l.append(int(d["modes"][i]))
        N = max(len(s) for s in S_l)
        E = len(S_l)
        sd, ad = S_l[0].shape[1], A_l[0].shape[2]
        S = np.zeros((E, N, sd), np.float32)
        A = np.zeros((E, N, H, ad), np.float32)
        mask = np.zeros((E, N), np.float32)
        for e in range(E):
            n = len(S_l[e])
            S[e, :n], A[e, :n], mask[e, :n] = S_l[e], A_l[e], 1
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
        self.s, self.a, self.mask = t(S), t(A), t(mask)
        self.c = t(C_l, torch.long)
        self.splus = t(np.stack(P_l))
        self.modes = t(M_l, torch.long)
        self.n = E

    def sample(self, B, gen=None):
        idx = torch.randint(0, self.n, (B,), device=self.s.device, generator=gen)
        return dict(s=self.s[idx], a=self.a[idx], mask=self.mask[idx], c=self.c[idx],
                    splus=self.splus[idx])


def mixed_batch(banks_and_weights, B):
    """Sample B episodes split across banks by weight; concatenate (pads N to the max)."""
    parts = []
    for bank, wgt in banks_and_weights:
        k = int(round(B * wgt))
        if k > 0:
            parts.append(bank.sample(k))
    N = max(p["s"].shape[1] for p in parts)
    out = {}
    for key in parts[0]:
        xs = []
        for p in parts:
            x = p[key]
            if key in ("s", "a", "mask") and x.shape[1] < N:
                pad = [0, 0] * (x.dim() - 2) + [0, N - x.shape[1]]
                x = torch.nn.functional.pad(x, pad)
            xs.append(x)
        out[key] = torch.cat(xs)
    return out
