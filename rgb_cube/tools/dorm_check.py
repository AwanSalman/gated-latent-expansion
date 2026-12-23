import torch
from dataclasses import replace
from visual_latent16.models import load_base, SkillPolicy, published_adapter_config, inference_checkpoint, load_skill
base,_=load_base("models/base.pt","cuda")
for ctx in (False,True):
    cfg=replace(published_adapter_config("keepout"),replace_base_latent=True,new_z_dim=16,sign_feature=False,dorm=True,dorm_alpha=0.3,dorm_context=ctx)
    m=SkillPolicy(base,cfg).cuda()
    names=[n for n,p in m.actor.named_parameters() if p.requires_grad]
    print("ctx",ctx,"trainable actor params:",sorted({n.split('.')[0] for n in names}), sum(p.numel() for n,p in m.actor.named_parameters() if p.requires_grad))
    x=torch.randn(5,128,device="cuda"); bz=torch.randn(5,16,device="cuda"); nz=torch.randn(5,16,device="cuda"); c=torch.randn(5,128,device="cuda")
    with torch.no_grad():
        a1=m.actor(x,bz,nz,c); ref=base.generator(x,nz); a0=m.actor(x,bz,nz,c,gate=0)
        g=torch.tensor([1,0,1,0,1],device="cuda"); ag=m.actor(x,bz,nz,c,gate=g)
    print(" init==base(z=skill code):",(a1-ref).abs().max().item()," gate0==base:",(a0-base.generator(x,bz)).abs().max().item(),
          " mixed gate rows ok:",(ag[1]-base.generator(x[1:2],bz[1:2])[0]).abs().max().item())
    # gradient reaches M&A, loss changes output
    m.actor.dorm_affine[0].bias.data+=0.1
    out=m.actor(x,bz,nz,c); out.sum().backward()
    print(" grad mapping:",m.actor.dorm_mapping[0].weight.grad.abs().sum().item()>0, " ctx grad:", None if m.actor.dorm_context is None else m.actor.dorm_context.weight.grad.abs().sum().item()>0)
    m.assert_frozen()
    torch.save(inference_checkpoint(m,"keepout",0,dict(image_size=getattr(base,"image_size",None) or 128)),"/tmp/dorm_ck.pt")
    m2,_=load_skill("/tmp/dorm_ck.pt",base,"cuda")
    with torch.no_grad(): print(" reload match:",(m2.actor(x,bz,nz,c)-m.actor(x,bz,nz,c)).abs().max().item(), m2.actor.config.dorm, m2.actor.config.dorm_alpha)
