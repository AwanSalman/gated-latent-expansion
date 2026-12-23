"""Networks: generator with gated skill add-ons, episode encoder, chunk discriminator.

All networks work on normalized states/actions. Shapes: s [B, N, sd] (N chunks per
episode), chunks [B, N, H, ad], per-episode vectors (z, c, s+) [B, ...].
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .utils import bspline_basis


def mlp(inp, hidden, out, n_layers):
    """n_layers Linear layers with SiLU in between."""
    layers, d = [], inp
    for _ in range(n_layers - 1):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def expand_to(v, s):
    """[B, k] -> [B, N, k] matching s [B, N, sd]."""
    if v.dim() == s.dim() - 1:
        v = v.unsqueeze(-2).expand(*s.shape[:-1], v.shape[-1])
    return v


class LoRALinear(nn.Module):
    """Linear layer with optional per-skill low-rank corrections: W' = W + g_k * B_k A_k."""

    def __init__(self, inp, out):
        super().__init__()
        self.base = nn.Linear(inp, out)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scale = {}

    def add_lora(self, name, rank, alpha):
        A = torch.empty(rank, self.base.in_features)
        nn.init.kaiming_uniform_(A, a=5 ** 0.5)
        self.lora_A[name] = nn.Parameter(A)
        self.lora_B[name] = nn.Parameter(torch.zeros(self.base.out_features, rank))  # starts at 0
        self.scale[name] = alpha / rank

    def forward(self, x, skill=None):
        y = self.base(x)
        if skill is not None and skill in self.lora_A:  # g_k = 1; otherwise the base layer only
            y = y + self.scale[skill] * (x @ self.lora_A[skill].t() @ self.lora_B[skill].t())
        return y


class Skill(nn.Module):
    """Add-on k: z_k -> w_k = M_k(z_k), and per-layer modulation A^k_l(w_k, s, s+)."""

    def __init__(self, kind, zk_dim, w_dim, sd, splus_dim, hidden, n_layers, scfg):
        super().__init__()
        assert kind in ("task", "modifier")
        self.kind, self.zk_dim, self.splus_dim = kind, zk_dim, splus_dim
        if zk_dim > 0:
            self.map = mlp(zk_dim, scfg.map_hidden, w_dim, scfg.map_layers)
        else:  # ablation without z_k: a learned constant style
            self.w_const = nn.Parameter(torch.zeros(w_dim))
        self.mods = nn.ModuleList()
        for _ in range(n_layers):
            m = mlp(w_dim + sd + splus_dim, scfg.mod_hidden, 2 * hidden, scfg.mod_layers)
            nn.init.zeros_(m[-1].weight)  # output layer starts at zero -> changes nothing
            nn.init.zeros_(m[-1].bias)
            self.mods.append(m)

    def style(self, zk, batch_shape):
        if self.zk_dim > 0:
            return self.map(zk)
        return self.w_const.expand(*batch_shape, -1)


class Generator(nn.Module):
    """a = G(s, z, c): StyleGAN-like MLP. w = f(z, c); layer l is modulated by A_l(w, s)."""

    def __init__(self, sd, ad, n_tasks, cfg):
        super().__init__()
        m = cfg.model
        self.sd, self.ad, self.n_tasks = sd, ad, n_tasks
        self.z_dim, self.w_dim, self.hidden, self.n_layers = m.z_dim, m.w_dim, m.hidden, m.n_layers
        H = cfg.chunk.horizon
        if m.head.type == "bspline":
            basis = bspline_basis(H, m.head.n_ctrl, m.head.degree)
        else:
            basis = torch.eye(H).numpy()
        self.register_buffer("basis", torch.as_tensor(basis))  # [H, K]
        self.n_ctrl = self.basis.shape[1]

        self.task_emb = nn.Embedding(n_tasks, m.c_emb)
        self.mapping = mlp(m.z_dim + m.c_emb, m.map_hidden, m.w_dim, m.map_layers)
        self.inp = LoRALinear(sd, m.hidden)
        self.blocks = nn.ModuleList([LoRALinear(m.hidden, m.hidden) for _ in range(m.n_layers)])
        self.mods = nn.ModuleList([mlp(m.w_dim + sd, m.mod_hidden, 2 * m.hidden, m.mod_layers)
                                   for _ in range(m.n_layers)])
        self.out = LoRALinear(m.hidden, self.n_ctrl * ad)
        self.act = nn.SiLU()
        self.register_buffer("w_avg", torch.zeros(m.w_dim))
        self.skills = nn.ModuleDict()
        self.skill_cfg = {}

    # -------------------------------------------------------------- base parts
    def style(self, z, c):
        return self.mapping(torch.cat([z, self.task_emb(c)], -1))

    @torch.no_grad()
    def update_w_avg(self, n=4096):
        dev = self.w_avg.device
        z = torch.randn(n, self.z_dim, device=dev)
        c = torch.randint(0, self.n_tasks, (n,), device=dev)
        self.w_avg.copy_(self.style(z, c).mean(0))

    def synth(self, s, w, skill=None, wk=None, s_plus=None):
        h = self.act(self.inp(s, skill))
        sk = self.skills[skill] if skill is not None else None
        for l in range(self.n_layers):
            h = self.blocks[l](h, skill)
            h = nn.functional.layer_norm(h, h.shape[-1:])
            mod = self.mods[l](torch.cat([w, s], -1))
            if sk is not None:
                x = [wk, s] + ([s_plus] if sk.splus_dim > 0 else [])
                mod = mod + sk.mods[l](torch.cat(x, -1))
            scale, shift = mod.chunk(2, -1)
            h = self.act(h * (1 + scale) + shift)
        ctrl = self.out(h, skill).view(*h.shape[:-1], self.n_ctrl, self.ad)
        return self.basis @ ctrl  # [..., H, ad]

    def forward(self, s, z=None, c=None, skill=None, zk=None, s_plus=None):
        """s [B,N,sd]; z [B,z_dim]; c [B]; zk [B,zk_dim]; s_plus [B,p]. skill=None: base only."""
        if skill is not None and self.skills[skill].kind == "task":
            w = self.w_avg.expand(*s.shape[:-1], -1)  # new task: base style fixed at the average
        else:
            w = expand_to(self.style(z, c), s)
        wk = None
        if skill is not None:
            sk = self.skills[skill]
            wk = sk.style(zk, (s.shape[0],)) if sk.zk_dim > 0 else sk.style(None, (s.shape[0],))
            wk = expand_to(wk, s)
            if s_plus is not None:
                s_plus = expand_to(s_plus, s)
        return self.synth(s, w, skill, wk, s_plus)

    # ------------------------------------------------------------------ skills
    def add_skill(self, name, kind, zk_dim, splus_dim, scfg):
        self.skills[name] = Skill(kind, zk_dim, self.w_dim, self.sd, splus_dim, self.hidden,
                                  self.n_layers, scfg).to(self.w_avg.device)
        targets = []
        if "inp" in scfg.lora_targets:
            targets.append(self.inp)
        if "blocks" in scfg.lora_targets:
            targets += list(self.blocks)
        if "out" in scfg.lora_targets:
            targets.append(self.out)
        for layer in targets:
            layer.add_lora(name, scfg.lora_rank, scfg.lora_alpha)
            layer.lora_A[name].data = layer.lora_A[name].data.to(self.w_avg.device)
            layer.lora_B[name].data = layer.lora_B[name].data.to(self.w_avg.device)
        self.skill_cfg[name] = dict(kind=kind, zk_dim=zk_dim, splus_dim=splus_dim)

    def skill_parameters(self, name):
        ps = list(self.skills[name].parameters())
        for layer in [self.inp, *self.blocks, self.out]:
            if name in layer.lora_A:
                ps += [layer.lora_A[name], layer.lora_B[name]]
        return ps

    def add_task(self):
        """For finetuning baselines: one more task embedding row (init = mean of the others)."""
        self.task_emb = grow_embedding(self.task_emb)
        self.n_tasks += 1


def grow_embedding(emb):
    new = nn.Embedding(emb.num_embeddings + 1, emb.embedding_dim).to(emb.weight.device)
    with torch.no_grad():
        new.weight[:-1] = emb.weight
        new.weight[-1] = emb.weight.mean(0)
    return new


class Encoder(nn.Module):
    """E(tau) -> (mu, logvar): reads all (s_t, chunk_t) of an episode, mean-pools."""

    def __init__(self, sd, ad, H, z_dim, n_tasks, splus_dim, cfg):
        super().__init__()
        e = cfg.model.encoder
        self.n_tasks, self.splus_dim = n_tasks, splus_dim
        c_emb = cfg.model.c_emb if n_tasks > 0 else 0
        self.task_emb = nn.Embedding(n_tasks, c_emb) if n_tasks > 0 else None
        self.phi = mlp(sd + H * ad + c_emb + splus_dim, e.hidden, e.hidden, e.layers)
        self.rho = mlp(e.hidden, e.hidden, 2 * z_dim, 2)
        self.lv_min, self.lv_max = e.logvar_min, e.logvar_max

    def forward(self, s, a, mask, c=None, s_plus=None):
        x = [s, a.flatten(-2)]
        if self.task_emb is not None:
            x.append(expand_to(self.task_emb(c), s))
        if self.splus_dim > 0:
            x.append(expand_to(s_plus, s))
        h = torch.nn.functional.silu(self.phi(torch.cat(x, -1)))
        m = mask.unsqueeze(-1)
        h = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mu, lv = self.rho(h).chunk(2, -1)
        return mu, lv.clamp(self.lv_min, self.lv_max)

    def add_task(self):
        self.task_emb = grow_embedding(self.task_emb)
        self.n_tasks += 1


class Discriminator(nn.Module):
    """D(s, a, c[, s+]) -> logit, one per chunk."""

    def __init__(self, sd, ad, H, n_tasks, cfg):
        super().__init__()
        d = cfg.model.disc
        self.task_emb = nn.Embedding(n_tasks, cfg.model.c_emb)
        self.inp = nn.Linear(sd + H * ad + cfg.model.c_emb, d.hidden)
        self.splus_in = None
        self.body = nn.Sequential(nn.LeakyReLU(0.2), mlp(d.hidden, d.hidden, 1, d.layers - 1))

    def forward(self, s, a, c, s_plus=None):
        h = self.inp(torch.cat([s, a.flatten(-2), expand_to(self.task_emb(c), s)], -1))
        if self.splus_in is not None:
            h = h + self.splus_in(expand_to(s_plus, s))
        return self.body(h).squeeze(-1)

    def copy_for_skill(self, kind, splus_dim):
        """D_k: a copy of D. New task: a single task row (mean of base rows). Modifier:
        an extra zero-initialized input for s+ (so D_k starts equal to D)."""
        dk = copy.deepcopy(self)
        if kind == "task":
            emb = nn.Embedding(1, self.task_emb.embedding_dim).to(self.inp.weight.device)
            with torch.no_grad():
                emb.weight[0] = self.task_emb.weight.mean(0)
            dk.task_emb = emb
        if splus_dim > 0:
            dk.splus_in = nn.Linear(splus_dim, self.inp.out_features, bias=False).to(self.inp.weight.device)
            nn.init.zeros_(dk.splus_in.weight)
        return dk

    def add_task(self):
        self.task_emb = grow_embedding(self.task_emb)
