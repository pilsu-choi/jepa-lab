"""Paired center and motion loss ablations on synthetic clips."""
import hashlib
import io
import sys
import time
from pathlib import Path

import torch
from torch import nn
from base import stream, digest, emit
from previous import update
from forecast import make_data
from experiments.physical.main import models
from study import head_for, features
from evaluate import decoder, predict, metrics

GRID = ("0.25","1","2","3","6","adaptive")


def gradient_stats(center, motion, head):
    def vec(loss):
        gs = torch.autograd.grad(loss, tuple(head.parameters()), retain_graph=True)
        return torch.cat([g.flatten() for g in gs])
    c, m = vec(center), vec(motion)
    cn, mn = c.norm(), m.norm()
    return torch.stack((cn, mn, c.dot(m)/(cn*mn).clamp_min(1e-20)))


def fit(x, y, seed, mode):
    torch.manual_seed(19000+seed)
    head = head_for("residual")
    init = digest(nn.utils.parameters_to_vector(head.parameters()).detach())
    opt = torch.optim.AdamW(head.parameters(), lr=.002)
    rng = stream(seed,88)
    history = []
    w = 1. if mode == "adaptive" else float(mode)
    for step in range(300):
        i = torch.randperm(4096,generator=rng,device="cuda")[:128]
        idx = torch.cat((i,i+4096))
        err = (x[idx]+head(x[idx]))-y[idx]
        l,r = err.chunk(2)
        c = ((l+r)/2).square().mean()
        m = ((l-r)/2).square().mean()
        if step % 10 == 0:
            g = gradient_stats(c,m,head)
            if mode == "adaptive":
                desired = float((g[0]/g[1].clamp_min(1e-12)).clamp(.25,6))
                w = .8*w + .2*desired
            history.append([step,*g.tolist(),w])
            if step == 0:
                torch.testing.assert_close(c+m,err.square().mean())
                torch.testing.assert_close(c+3*m,err.square().mean()+.5*(l-r).square().mean())
        update(opt,c+w*m)
    return head,init,history


def train_heads(seed,name,net,modes,tests):
    net.requires_grad_(False)
    dataset, inputs = features(net,seed)
    x,y,mu,scale = dataset[False]
    read_data = make_data(seed,95)
    read = decoder(net,read_data,False)
    read_hash = digest(read_data[0])
    for mode in modes:
        head,initial,history = fit(x,y,seed,mode)
        path = Path("/out",f"{seed}-{name}-weight-{mode}.pt")
        with path.open("xb") as f:
            torch.save(dict(head=head.state_dict(),seed=seed,name=name,mode=mode,
                            mu=mu,scale=scale),f)
        blob = path.read_bytes()
        state = torch.load(io.BytesIO(blob), weights_only=True)
        with torch.no_grad():
            before = head(x[:128])
            head.load_state_dict(state["head"])
            torch.testing.assert_close(before,head(x[:128]))
            results = {}
            for env,(frames,future) in tests.items():
                hold,preds = predict(frames,net,read,"residual",(head,mu,scale,1.))
                results[env] = dict(test=digest(frames),**metrics(hold,preds,future))
        emit(status="head",seed=seed,name=name,mode=mode,inputs=inputs,initial=initial,
             fit=read_hash,sha256=hashlib.sha256(blob).hexdigest(),results=results,grad=history)


def standard(seed):
    x,_,p,_,v = make_data(seed,96)
    return {"standard":(x,[p+k*v for k in (1,2,3)])}


if __name__ == "__main__":
    start = time.monotonic()
    emit(status="env",commit=sys.argv[1],experiment=sys.argv[2],gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__),cuda=torch.version.cuda)
    if sys.argv[2] == "024-026":
        for seed,name,net,_ in models():
            train_heads(seed,name,net,GRID,standard(seed))
    else:
        assert sys.argv[2] == "027-028"
        from generalize import fresh_models, scenarios
        for seed,name,net in fresh_models(sys.argv[1]):
            train_heads(seed,name,net,("1","2","3","adaptive"),
                        {**standard(seed), **scenarios(seed)})
    emit(status="end",seconds=time.monotonic()-start)
