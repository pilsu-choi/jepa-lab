"""Matched synthetic experiments. Auxiliary projection is never used at inference."""
import hashlib
import torch
from torch import nn
from base import emit, stream, sample, views, split_data, digest
from previous import encoder, update
from dynamics import save
from common import probe
from transform import whiten


def mse(pred, target, weighted):
    error = pred-target
    if weighted:
        # Detached target covariance. Equalize mean squared singular weight.
        centered = target.double()-target.double().mean(0)
        vals, u = torch.linalg.eigh(centered.T @ centered / (len(target)-1))
        w = (vals.clamp_min(0)+1e-3*vals.mean().clamp_min(1e-12)).rsqrt()
        w = w/w.square().mean().sqrt()
        error = error @ (u*w).float()
    return error.square().mean()


def train(seed, name, fit, test, commit, auxiliary=None):
    torch.manual_seed(seed)
    net = encoder("cnn").cuda()
    head = nn.Sequential(nn.Linear(32,64), nn.GELU(), nn.Linear(64,32)).cuda()
    params = [*net.parameters(), *head.parameters()]
    init = digest(nn.utils.parameters_to_vector(params).detach())
    if auxiliary:
        proj = nn.Sequential(nn.Linear(32,64), nn.BatchNorm1d(64),
                             nn.GELU(), nn.Linear(64,32)).cuda()
        params.extend(proj.parameters())
    opt = torch.optim.AdamW(params, lr=.002)
    rng = stream(seed, 1)
    hashes = hashlib.sha256()
    for step in range(300):
        x, y = views(sample(256, rng), "copy")
        hashes.update(x.cpu().numpy().tobytes())
        h = net(x)
        with torch.no_grad():
            target = net(y)
        loss = mse(head(h), target, name == "weighted")
        if auxiliary:
            loss = loss + auxiliary(name, h, target, proj, seed, step)
        else:
            loss = loss + (.5-(h.var(0)+1e-4).sqrt()).relu().mean()
        update(opt, loss)
    if auxiliary:
        torch.save(proj.state_dict(), f"/out/{seed}-{name}-projection.pt")
    sha = save(net, head, opt, seed, 300, name)
    with torch.no_grad():
        a, b = net(fit[0]), net(test[0])
        eigen = torch.linalg.svdvals((a-a.mean(0)).double()).square()
        p = eigen/eigen.sum()
        rank = float(torch.exp(-torch.special.xlogy(p,p).sum()))
    args = fit[1][:,2:], test[1][:,2:], seed
    emit(status="done", seed=seed, name=name, sha256=sha, inputs=hashes.hexdigest(),
         initial=init, rank=rank, std=float(a.std(0).mean()), r2=probe(a,b,*args),
         zca=probe(*whiten(a,b),*args))
    return init, hashes.hexdigest()


def run(exp, commit):
    if exp == "012":
        from regularizers import checks
        checks()
    for seed in range(50, 55):
        fit, test = (split_data(seed, i) for i in (2, 4))
        emit(status="split", seed=seed, hashes=[digest(d[0]) for d in (fit,test)])
        if exp == "011":
            arms = [("baseline",None), ("weighted",None)]
        else:
            from regularizers import auxiliary
            arms = [(n,auxiliary) for n in ("vicreg","sigreg","sadl")]
        matched = set()
        for name, aux in arms:
            matched.add(train(seed, name, fit, test, commit, aux))
            assert len(matched) == 1
