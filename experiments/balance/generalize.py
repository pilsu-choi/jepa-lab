"""Matched position, noise and speed/heading interventions at evaluation only."""
import math
import torch
from base import stream, pixels


def scenarios(seed):
    n=2048
    rng=stream(seed,97)

    def uniform(*shape):
        return torch.rand(*shape,generator=rng,device="cuda")

    p=(5+5*uniform(n,2)).repeat(2,1)
    noise=.4*uniform(n,2,16,16).repeat(2,1,1,1)
    angle=uniform(n)*2*math.pi
    axis=(uniform(n)*4).floor()*(math.pi/2)+(uniform(n)-.5)*.2
    result={}
    for name,speed,theta in (("slow",.3,angle),("medium",.8,angle),("fast",1.5,angle),
                             ("axes",.8,axis),("diagonal",.8,axis+math.pi/4)):
        v=speed*torch.stack((theta.cos(),theta.sin()),1)
        v=torch.cat((v,-v))
        pos=torch.stack((p-v,p),1)
        dot=(-(pixels-pos[:,:,None,None]).square().sum(-1)/1.5).exp()
        frames=dot+noise
        future=[p+k*v for k in (1,2,3)]
        torch.testing.assert_close(v.norm(dim=1),torch.full_like(v[:,0],speed))
        assert torch.equal(*frames[:,1].chunk(2))
        assert future[-1].min()>=0 and future[-1].max()<=15
        result[name]=(frames,future)
    return result


def fresh_models(commit):
    from base import split_data
    from learning import train
    from regularizers import auxiliary, checks
    from common import encoder
    from pathlib import Path

    checks()
    for seed in range(60,65):
        fit,test = split_data(seed,2), split_data(seed,4)
        hashes=set()
        for name in ("baseline","weighted","vicreg","sigreg","sadl"):
            aux = auxiliary if name in ("vicreg","sigreg","sadl") else None
            hashes.add(train(seed,name,fit,test,commit,aux))
            assert len(hashes)==1
            state=torch.load(Path("/out",f"{seed}-{name}-300.pt"),weights_only=True)
            assert state["seed"]==seed and state["step"]==300
            net=encoder("cnn").cuda().eval()
            net.load_state_dict(state["encoder"])
            yield seed,name,net
