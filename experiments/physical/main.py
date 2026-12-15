"""Frozen-head diagnostics. Each stage uses fresh paired trajectories."""
import json
import sys
import time
from pathlib import Path
import torch
from torch import nn
from base import digest, emit
from forecast import make_data, rmse
from common import load_state, encoder
from previous import score

ARMS = ("baseline", "weighted", "vicreg", "sigreg", "sadl")


def models():
    for exp, folder in (("011", "run-011-XRiikPAz"), ("012", "run-012-qmJNyddy")):
        for row in map(json.loads, Path(f"experiments/geometry/{exp}.jsonl").read_text().splitlines()):
            if row["status"] != "done":
                continue
            seed, name = row["seed"], row["name"]
            state = load_state(f"/runs/{exp}/{folder}/{seed}-{name}-300.pt", row["sha256"])
            assert state["seed"] == seed and state["step"] == 300
            net = encoder("cnn").cuda().eval()
            head = nn.Sequential(nn.Linear(32,64), nn.GELU(), nn.Linear(64,32)).cuda().eval()
            net.load_state_dict(state["encoder"])
            head.load_state_dict(state["head"])
            yield seed, name, net, head


def ridge(z, coord):
    mu = z.double().mean(0)
    x = z.double()-mu
    center = coord.double().mean(0)
    gram = x.T @ x
    reg = .001 * gram.diag().mean().clamp_min(1e-10)
    w = torch.linalg.solve(gram + reg*torch.eye(x.shape[1], device=x.device), x.T@(coord.double()-center))
    return lambda data: ((data.double()-mu)@w+center).float()


def split(seed, stage):
    i = 75 + 2*(stage-14)
    fit, test = make_data(seed, i), make_data(seed, i+1)
    assert digest(fit[0]) != digest(test[0])
    return fit, test


def distribution(net, head, fit, test):
    def features(d):
        return net(d[0]).double(), head(net(d[0])).double(), net(d[1]).double()

    def cov(z):
        a = z-z.mean(0)
        return a.T @ a / len(a)

    _, _, independent = features(fit)
    current, pred, target = features(test)
    c = cov(target)
    result = {}
    for name, z in (("pred", pred), ("current", current), ("independent", independent)):
        result[name+"_mean"] = float((z.mean(0)-target.mean(0)).norm()/c.trace().sqrt())
        result[name+"_cov"] = float((cov(z)-c).norm()/c.norm())
        result[name+"_spread"] = float(cov(z).trace()/c.trace())
    return result


def branch(pred, v):
    a, b = pred.chunk(2)
    return score((a-b)/2, v[:len(a)])


def decoders(net, head, fit, test):
    a, b, p, q, _ = fit
    x, y, _, future, v = test
    train, target = net(a), net(b)
    z = net(x)
    pred = head(z)
    read = ridge(target, q)
    variants = dict(transfer=read(pred), matched=ridge(head(train),q)(pred),
                    direct=ridge(train,q)(z), hold=ridge(train,p)(z), oracle=read(net(y)))
    results = {k:rmse(t, future) for k,t in variants.items()}
    for k in ("matched","direct","transfer"):
        results[k+"_branch"] = branch(variants[k], v)
    return results


def rollout(net, head, fit, test):
    # A single fixed decoder for every horizon. No future frames fed to the head.
    x, y, p, q, _ = fit
    decode = ridge(torch.cat((net(x),net(y))), torch.cat((p,q)))
    z = net(test[0])
    hold = decode(z)
    out = {}
    for k in (1,2,3):
        z = head(z)
        future = test[2] + k*test[4]
        assert future.min() >= 0 and future.max() <= 15
        pos = decode(z)
        out.update({f"pred{k}":rmse(pos,future), f"hold{k}":rmse(hold,future),
                    f"branch{k}":branch(pos, k*test[4])})
    return out


def distances(net, head, fit, test):
    # Pair disjoint trajectories, excluding their opposite-velocity duplicates.
    a = net(fit[1]).double()
    eig, u = torch.linalg.eigh(torch.cov(a.T))
    white = u * (eig.clamp_min(0)+1e-5*eig.mean()).rsqrt()
    decoder = ridge(a, fit[3])
    z = net(test[1]).double()
    def dist(x):
        l, r = x[:2048].chunk(2)
        return (l-r).double().norm(dim=1)

    def corr(x,y):
        return float(torch.corrcoef(torch.stack((x,y)))[0,1])

    xy, dv = dist(test[3]), dist(test[4])
    outputs = {}
    for name, x in (("raw",z), ("white",z@white), ("decoded",decoder(z))):
        outputs[name+"_xy"] = corr(dist(x), xy)
        outputs[name+"_dv"] = corr(dist(x), dv)
    return outputs


@torch.no_grad()
def validate():
    fns = (distribution, decoders, rollout, distances)
    for seed, name, net, head in models():
        for stage, fn in enumerate(fns, 14):
            fit, test = split(seed, stage)
            emit(status="done", stage=stage, seed=seed, name=name,
                 hashes=[digest(d[0]) for d in (fit,test)], **fn(net,head,fit,test))


if __name__ == "__main__":
    start = time.monotonic()
    emit(status="env", commit=sys.argv[1], gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda)
    if sys.argv[2] == "018":
        from objective import run
        run()
    else:
        assert sys.argv[2] == "014-017"
        validate()
    emit(status="end", seconds=time.monotonic()-start)
