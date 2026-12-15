"""EXP-019 to 023, matched predictors for fixed synthetic-motion encoders."""
import hashlib
import io
import sys
import time
from pathlib import Path
import torch
from torch import nn
from base import sample, views, stream, digest, emit
from previous import update
from experiments.physical.main import models

MODES = ("residual", "paired", "shuffle", "difference", "split", "masked")


def head_for(mode):
    width = 64 if mode in ("split", "masked") else 32
    return nn.Sequential(nn.Linear(width,64), nn.GELU(), nn.Linear(64,width)).cuda()


def single(net, frame):
    return net(torch.stack((frame, frame), dim=1))


def states(net, x, y, separate):
    if not separate:
        return net(x), net(y)
    prev = single(net, x[:,0])
    now = single(net, x[:,1])
    future = single(net, y[:,1])
    return torch.cat((now, now-prev),1), torch.cat((future, future-now),1)


@torch.no_grad()
def features(net, seed):
    batch = sample(4096, stream(seed, 87), paired=True)
    x, y = views(batch, "copy")
    assert torch.equal(x[:4096,1], x[4096:,1])
    assert torch.equal(batch[-1][:4096], -batch[-1][4096:])
    # Only the images and pair membership enter training.
    result = {}
    for separate in (False, True):
        chunks = [states(net, a, b, separate) for a,b in zip(x.split(512), y.split(512))]
        a, b = [torch.cat(items) for items in zip(*chunks)]
        mu = a.mean(0)
        scales = [c.var(0).mean().sqrt().clamp_min(1e-6).expand(32) for c in a.split(32,1)]
        scale = torch.cat(scales)
        result[separate] = ((a-mu)/scale, (b-mu)/scale, mu, scale)
    return result, digest(x)


def next_z(head, x, mode, step_scale):
    if mode in ("split","masked"):
        q, v = x.chunk(2,1)
        feed = x if mode == "split" else torch.cat((q, torch.zeros_like(v)),1)
        dq, new_v = head(feed).chunk(2,1)
        return torch.cat((q+dq,new_v),1)
    return x + step_scale*head(x)


def train(net, seed, name):
    net.requires_grad_(False)
    dataset, inputs = features(net, seed)
    for mode in MODES:
        x,y,mu,scale = dataset[mode in ("split","masked")]
        torch.manual_seed(19000+seed)
        head = head_for(mode)
        init = digest(nn.utils.parameters_to_vector(head.parameters()).detach())
        opt = torch.optim.AdamW(head.parameters(),lr=.002)
        rng = stream(seed,88)
        random_pairs = stream(seed,89)
        step_scale = (y-x).square().mean().sqrt().clamp_min(1e-6) if mode=="difference" else 1.
        for _ in range(300):
            i = torch.randperm(4096, generator=rng, device="cuda")[:128]
            idx = torch.cat((i, i+4096))
            a, b = x[idx], y[idx]
            if mode == "difference":
                loss = (head(a)-(b-a)/step_scale).square().mean()
            else:
                err = next_z(head, a, mode, step_scale)-b
                loss = err.square().mean()
                if mode in ("paired","shuffle"):
                    left, right = err.chunk(2)
                    if mode == "shuffle":
                        # A nonzero cyclic shift cannot preserve an original pair.
                        shift = torch.randint(1,128,(),device="cuda",generator=random_pairs)
                        right = right[(torch.arange(128,device="cuda")+shift)%128]
                    loss = loss + .5*(left-right).square().mean()
            update(opt,loss)
        path = Path("/out",f"{seed}-{name}-{mode}.pt")
        with path.open("xb") as f:
            torch.save(dict(seed=seed,name=name,mode=mode,head=head.state_dict(),
                            mu=mu,scale=scale,step_scale=step_scale),f)
        blob = path.read_bytes()
        saved = torch.load(io.BytesIO(blob),weights_only=True)
        with torch.no_grad():
            first = next_z(head,x[:64],mode,step_scale)
            head.load_state_dict(saved["head"])
            torch.testing.assert_close(first,next_z(head,x[:64],mode,saved["step_scale"]))
            assert torch.isfinite(first).all()
        emit(status="done",seed=seed,name=name,mode=mode,inputs=inputs,initial=init,
             sha256=hashlib.sha256(blob).hexdigest(),step_scale=float(step_scale))


if __name__ == "__main__":
    start = time.monotonic()
    emit(status="env",commit=sys.argv[1],experiment=sys.argv[2],gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__),cuda=torch.version.cuda)
    if sys.argv[2] == "019-021":
        for seed,name,net,_ in models():
            train(net,seed,name)
    else:
        from evaluate import run
        run(sys.argv[2])
    emit(status="end",seconds=time.monotonic()-start)
