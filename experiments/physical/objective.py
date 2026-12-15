"""EXP-018. Factorial intervention on frozen encoders with no coordinate labels."""
import hashlib
import io
from pathlib import Path

import torch
from torch import nn
from base import stream, views, sample, digest, emit
from previous import update
from forecast import make_data, reader, rmse
from main import models, branch


def covariance(x):
    a = x-x.mean(0)
    return a.T @ a / len(a)


def objective(pred, target, align):
    loss = (pred-target).square().mean()
    if align:
        cov = covariance(target)
        loss = loss + .1*(covariance(pred)-cov).square().sum()/cov.square().sum().clamp_min(1e-8)
    return loss


@torch.no_grad()
def training_data(net, seed):
    rng = stream(seed, 83)
    a, b = [], []
    for _ in range(16):
        x, y = views(sample(512, rng), "copy")
        a.append(net(x))
        b.append(net(y))
    return torch.cat(a), torch.cat(b)


def run():
    for seed, name, net, _ in models():
        net.requires_grad_(False)
        x, y = training_data(net, seed)
        mu = x.mean(0)
        scale = x.var(0).mean().sqrt().clamp_min(1e-6)
        x, y = (x-mu)/scale, (y-mu)/scale
        fit, test = (make_data(seed,i) for i in (84,85))
        hashes = [digest(d[0]) for d in (fit,test)]
        decode = reader(net, fit)
        z = net(test[0])
        hold = decode(z)
        val_target = net(test[1])
        assert objective(y, y, True) == 0
        torch.testing.assert_close(covariance(y), covariance(y+1))
        for residual in (False,True):
            for align in (False,True):
                mode = ("delta" if residual else "plain")+("_cov" if align else "")
                torch.manual_seed(18000+seed)
                head = nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32)).cuda()
                init = digest(nn.utils.parameters_to_vector(head.parameters()).detach())
                opt = torch.optim.AdamW(head.parameters(), lr=.002)
                rng = stream(seed,86)

                def predict(a):
                    return a+head(a) if residual else head(a)

                for step in range(300):
                    idx = torch.randint(len(x), (256,), generator=rng, device="cuda")
                    update(opt, objective(predict(x[idx]), y[idx], align))

                path = Path("/out", f"{seed}-{name}-{mode}.pt")
                with path.open("xb") as f:
                    torch.save(dict(head=head.state_dict(), mu=mu, scale=scale,
                                    mode=mode, seed=seed, name=name),f)
                blob = path.read_bytes()
                restored = torch.load(io.BytesIO(blob), weights_only=True)
                with torch.no_grad():
                    a = (z-mu)/scale
                    first = predict(a)
                    head.load_state_dict(restored["head"])
                    torch.testing.assert_close(first, predict(a))
                    fields = {}
                    for k in (1,2,3):
                        a = predict(a)
                        pred = a*scale+mu
                        pos = decode(pred)
                        truth = test[2]+k*test[4]
                        if k == 1:
                            fields["cov_gap"] = float((covariance(pred)-covariance(val_target)).norm()
                                                       /covariance(val_target).norm())
                            fields["ratio"] = float((pred-val_target).square().mean()
                                                    /(z-val_target).square().mean())
                        fields[f"pred{k}"] = rmse(pos,truth)
                        fields[f"hold{k}"] = rmse(hold,truth)
                        fields[f"branch{k}"] = branch(pos,k*test[4])
                emit(status="done", stage=18, name=name, mode=mode, seed=seed, hashes=hashes,
                     initial=init, training=digest(x), sha256=hashlib.sha256(blob).hexdigest(), **fields)
