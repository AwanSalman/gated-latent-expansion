"""Add an optional diversity-sensitive (DSGAN-style mode-seeking) term to the RGB skill trainer.
Off by default (DIVERSITY['weight'] == 0); rgb_baselines.train sets it. Run from ~/dgn_rgb. Idempotent.

    gap(z1, z2)  = masked mean |G(x, z1) - G(x, z2)| over the action chunk (same observations x)
    L_div        = -weight * mean( min(gap / mean|z1 - z2|, tau) )
"""
from pathlib import Path

p = Path("visual_cube16/train_posterior_sample.py")
s = p.read_text()
if "DIVERSITY = dict(" not in s:
    anchor = "from visual_latent16.core import kl_loss\n"
    assert s.count(anchor) == 1
    s = s.replace(anchor, anchor + "\nDIVERSITY = dict(weight=0., tau=1., batch=8)  # set by rgb_baselines.train; 0 = off\n", 1)
    line = "            loss = cfg.rec * rec_loss + cfg.latent * cycle + cfg.kl * kl + adv_scale * adversarial + cfg.keep * preservation\n"
    assert s.count(line) == 1, s.count(line)
    s = s.replace(line, line + (
        "            if DIVERSITY['weight'] and task != 'base':\n"
        "                count = min(DIVERSITY['batch'], len(actions))\n"
        "                z1, z2 = torch.randn_like(mu[:count]), torch.randn_like(mu[:count])\n"
        "                g1, g2 = generate(z1, count)[0], generate(z2, count)[0]\n"
        "                gap = (g1 - g2).abs().mean(-1)\n"
        "                m = mask[:count].to(gap.dtype)\n"
        "                if m.dim() > gap.dim():\n"
        "                    m = m.mean(-1)\n"
        "                while m.dim() < gap.dim():\n"
        "                    m = m[..., None]\n"
        "                m = m.expand_as(gap)\n"
        "                gap = (gap * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1.)\n"
        "                ratio = gap / (z1 - z2).abs().mean(-1).clamp_min(1e-6)\n"
        "                diversity_term = ratio.clamp(max=DIVERSITY['tau']).mean()\n"
        "                loss = loss - DIVERSITY['weight'] * diversity_term\n"
        "                if step % 25 == 0:\n"
        "                    with (run / 'diversity.jsonl').open('a') as handle:\n"
        "                        handle.write(json.dumps(dict(step=step, ratio=float(ratio.detach().mean()),\n"
        "                                                     term=float(diversity_term.detach()))) + '\\n')\n"), 1)
    p.write_text(s)
print("patched")
