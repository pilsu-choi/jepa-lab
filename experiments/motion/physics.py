"""Counterfactual continuations from identical two-frame observations."""
import torch
from base import stream, pixels


def scenarios(seed):
    rng = stream(seed,92)
    n = 2048

    def rand(*shape):
        return torch.rand(*shape,device="cuda",generator=rng)

    def render(p,v):
        positions = torch.stack((p-v,p),1)
        dot = (-(pixels-positions[:,:,None,None]).square().sum(-1)/1.5).exp()
        return dot+.4*rand(n,2,16,16).repeat(2,1,1,1)

    def future(p,v,acc=(0.,0.)):
        a = p.new_tensor(acc)
        return [p+k*v+.5*k*k*a for k in (1,2,3)]

    p = (4.5+6*rand(n,2)).repeat(2,1)
    v = 2*rand(n,2)-1
    v = torch.cat((v,-v))
    x = render(p,v)
    free = future(p,v)
    out = {"free":(x,free),"acceleration":(x,future(p,v,(0.,.2))),
           "gravity":(x,future(p,v,(.2,0.)))}
    for key in ("acceleration","gravity"):
        torch.testing.assert_close((out[key][1][2]-free[2]).norm(dim=1),
                                   torch.full_like(v[:,0],.9))

    # Right wall, first branch hits at t=1.5. The history has no collision.
    vx = .4+.6*rand(n)
    vy = 2*rand(n)-1
    p = torch.stack((4.5+6*rand(n),11.5-1.5*vx),1).repeat(2,1)
    v = torch.stack((vy,vx),1)
    v = torch.cat((v,-v))
    x = render(p,v)
    free = future(p,v)
    wall = [q.clone() for q in free]
    for q in wall:
        q[:,1] = 11.5-(q[:,1]-11.5).abs()
    assert (free[0][:,1]<11.5).all() and (free[1][:n,1]>11.5).all()
    torch.testing.assert_close(wall[2][:n,1],p[:n,1])
    torch.testing.assert_close(wall[2][n:],free[2][n:])
    out.update(wall=(x,wall),wall_free=(x,free))
    for inputs,targets in out.values():
        assert torch.equal(*inputs[:,1].chunk(2))
        assert all(q.min()>=0 and q.max()<=15 for q in targets)
    return out
