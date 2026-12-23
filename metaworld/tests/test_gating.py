"""Checks the 'nothing is forgotten' property and the zero-init of the add-on.

  python -m pytest tests/        (or: python tests/test_gating.py)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gle.config import load_config  # noqa: E402
from gle.models import Generator  # noqa: E402


def _model():
    torch.manual_seed(0)
    cfg = load_config("configs/toy.yaml")
    G = Generator(6, 2, 2, cfg)
    return cfg, G


def test_gate_off_equals_base_exactly():
    cfg, G = _model()
    s, z, c = torch.randn(3, 5, 6), torch.randn(3, cfg.model.z_dim), torch.tensor([0, 1, 1])
    before = G(s, z, c).clone()
    G.add_skill("new", "modifier", 4, 3, cfg.skill)
    # train the add-on a bit so its parameters are non-zero
    opt = torch.optim.SGD(G.skill_parameters("new"), lr=0.1)
    for _ in range(5):
        out = G(s, z, c, skill="new", zk=torch.randn(3, 4), s_plus=torch.randn(3, 3))
        out.pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    on = G(s, z, c, skill="new", zk=torch.randn(3, 4), s_plus=torch.randn(3, 3))
    assert not torch.equal(on, before)  # the add-on does something
    assert torch.equal(G(s, z, c), before)  # switch off -> identical to the base


def test_addon_starts_as_identity():
    cfg, G = _model()
    s, z, c = torch.randn(3, 5, 6), torch.randn(3, cfg.model.z_dim), torch.tensor([0, 1, 1])
    base = G(s, z, c)
    G.add_skill("m", "modifier", 4, 3, cfg.skill)
    on = G(s, z, c, skill="m", zk=torch.randn(3, 4), s_plus=torch.randn(3, 3))
    assert torch.allclose(on, base)


def test_chunk_shape():
    cfg, G = _model()
    out = G(torch.randn(2, 4, 6), torch.randn(2, cfg.model.z_dim), torch.tensor([0, 1]))
    assert out.shape == (2, 4, cfg.chunk.horizon, 2)


if __name__ == "__main__":
    test_gate_off_equals_base_exactly()
    test_addon_starts_as_identity()
    test_chunk_shape()
    print("all tests passed")
