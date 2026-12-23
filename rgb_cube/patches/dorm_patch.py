"""Add the DoRM baseline (Wu et al., NeurIPS 2023) to visual_latent16 as an adapter mode.

DoRM: freeze the source generator; add a new mapping network f_t and new affine layers A_t
(the M&A module), initialised as copies of the source f_s, A_s; the style used by every
modulated block is  s = alpha * A_t(f_t(z)) + (1 - alpha) * A_s(f_s(z))  (paper Eq. 3).
No LoRA, no context-modulation net, no extra latent.  dorm_context=True additionally feeds
the skill's observed RGB context into the first layer of f_t (zero-initialised columns).
Run from ~/dgn_rgb.  Idempotent.
"""
from pathlib import Path

adapters = Path("visual_latent16/adapters.py")
models = Path("visual_latent16/models.py")

a = adapters.read_text()
if "dorm: bool" not in a:
    a = a.replace(
        "    replace_base_latent: bool = False\n",
        "    replace_base_latent: bool = False\n"
        "    dorm: bool = False\n"
        "    dorm_alpha: float = 1.0\n"
        "    dorm_context: bool = False\n", 1)
    old = ("        if c.sign_feature:\n"
           "            nz = torch.cat([nz, torch.sign(nz[:, :1])], -1)\n"
           "        wn = self.mapping(nz)\n")
    assert a.count(old) == 1
    a = a.replace(old, (
        "        if c.dorm:\n"
        "            return self._dorm_forward(state, base_z, x, generator_z, context, gate, return_logits, backbone, leading)\n"
        + old), 1)
    old = ("    def trainable(self):\n")
    assert a.count(old) == 1
    a = a.replace(old, (
        "    def _dorm_forward(self, state, base_z, x, z, context, gate, return_logits, backbone, leading):\n"
        "        \"\"\"DoRM: frozen synthesis; style = alpha*A_t(f_t(z)) + (1-alpha)*A_s(f_s(z)).\"\"\"\n"
        "        c, b = self.config, self.base_config\n"
        "        w_s = backbone.mapping(z)\n"
        "        pre = self.dorm_mapping[0](z)\n"
        "        if self.dorm_context is not None:\n"
        "            pre = pre + self.dorm_context(context.reshape(-1, c.context_dim))\n"
        "        w_t = self.dorm_mapping[1:](pre)\n"
        "        h = F.leaky_relu(backbone.state_input(x), .2)\n"
        "        for i, block in enumerate(backbone.blocks):\n"
        "            style = (1-c.dorm_alpha)*block.style(w_s) + c.dorm_alpha*self.dorm_affine[i](w_t)\n"
        "            scale, shift = style.chunk(2, -1)\n"
        "            h = (h+F.leaky_relu(block.norm(block.linear(h))*(1+scale)+shift, .2))*2**-.5\n"
        "        out = backbone.to_actions(h)\n"
        "        actions = out.tanh().reshape(*leading, b.horizon, b.action_dim)\n"
        "        logits = out.reshape(*leading, b.horizon, b.action_dim) if return_logits else None\n"
        "        if torch.is_tensor(gate):\n"
        "            actions = torch.where(gate.bool()[..., None, None], actions, self.base(state, base_z))\n"
        "            if return_logits:\n"
        "                logits = torch.where(gate.bool()[..., None, None], logits, self.base_logits(state, base_z))\n"
        "        return (actions, logits) if return_logits else actions\n\n"
        + old), 1)
    adapters.write_text(a)

m = models.read_text()
if "dorm_mapping" not in m:
    old = ("        self.mapping=nn.Sequential(nn.Linear(c.new_z_dim+int(c.sign_feature),c.style_dim)")
    assert m.count(old) == 1
    m = m.replace(old, (
        "        if c.dorm:\n"
        "            # DoRM baseline: new M&A module = trainable copies of the frozen mapping and affine layers.\n"
        "            self.mapping=self.context=self.input_lora=self.layer_lora=self.output_lora=None\n"
        "            self.modulations=self.output_modulation=None\n"
        "            self.dorm_mapping=deepcopy(self.base.mapping).requires_grad_(True)\n"
        "            self.dorm_affine=nn.ModuleList([deepcopy(block.style).requires_grad_(True) for block in self.base.blocks])\n"
        "            self.dorm_context=nn.Linear(c.context_dim,self.base.mapping[0].out_features,bias=False) if c.dorm_context else None\n"
        "            if self.dorm_context is not None:nn.init.zeros_(self.dorm_context.weight)\n"
        "            self.execute_steps=8\n"
        "            return\n"
        + old), 1)
    models.write_text(m)
print("patched")
