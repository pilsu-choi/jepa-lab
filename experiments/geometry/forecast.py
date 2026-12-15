"""EXP-013. Read predicted states using a decoder fit only on observed states."""
import json
from pathlib import Path
import torch
from torch import nn
from base import emit, sample, stream, views, digest
from common import load_state, encoder
from previous import score


def make_data(seed, split):
    batch = sample(2048, stream(seed, split), paired=True)
    x, y = views(batch, "copy")
    pos, v = batch[2:]
    assert torch.equal(x[:,1], y[:,0])
    assert torch.equal(x[:2048,1], x[2048:,1])
    torch.testing.assert_close(pos[:2048,2]-pos[2048:,2], 2*v[:2048], atol=1e-5, rtol=0)
    return x, y, pos[:,1], pos[:,2], v


def reader(net, data):
    x, y, p, future, _ = data
    states = torch.cat((net(x), net(y))).double()
    coords = torch.cat((p, future)).double()
    mu, center = states.mean(0), coords.mean(0)
    a = states-mu
    gram = a.T @ a
    lam = .001*gram.diag().mean().clamp_min(1e-8)
    w = torch.linalg.solve(gram + lam*torch.eye(32,device="cuda"), a.T@(coords-center))
    return lambda z: ((z.double()-mu)@w+center).float()


def rmse(pred, truth):
    return float((pred-truth).square().sum(1).mean().sqrt())


@torch.no_grad()
def run(diagnostic=False):
    manifest = {}
    for exp, folder in [("011", "run-011-XRiikPAz"), ("012","run-012-qmJNyddy")]:
        rows = map(json.loads, Path(f"experiments/geometry/{exp}.jsonl").read_text().splitlines())
        for r in rows:
            if r["status"] == "done":
                s, name = r["seed"], r["name"]
                manifest[s,name] = (f"/runs/{exp}/{folder}/{s}-{name}-300.pt", r["sha256"])
    for seed in range(50,55):
        fit, test = [make_data(seed, i) for i in ((73,74) if diagnostic else (71,72))]
        emit(status="split", seed=seed, hashes=[digest(d[0]) for d in (fit,test)])
        x, y, current, future, v = test
        for name in ("baseline","weighted","vicreg","sigreg","sadl"):
            state = load_state(*manifest[seed,name])
            assert state["seed"] == seed and state["step"] == 300
            net = encoder("cnn").cuda().eval()
            head = nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32)).cuda().eval()
            net.load_state_dict(state["encoder"])
            head.load_state_dict(state["head"])
            decode = reader(net, fit)
            z = net(x)
            pred = decode(head(z))
            if diagnostic:
                # Offset from the calibration split only. Do not refit the reader.
                fit_z = net(fit[0])
                offset = (net(fit[1])-head(fit_z)).mean(0)
                adjusted = decode(head(z)+offset)
                target = net(y)
                static = decode(z)
                control = decode(z+(net(fit[1])-fit_z).mean(0))
                emit(status="done", seed=seed, name=name,
                     rmse=rmse(pred,future), persistence=rmse(static,future),
                     adjusted=rmse(adjusted,future), control=rmse(control,future),
                     latent_ratio=float((head(z)-target).square().mean() /
                                        (z-target).square().mean()),
                     r2=score(adjusted,future))
                continue
            # Opposite velocities cancel error common to the two predicted positions.
            branch = (pred[:2048]-pred[2048:])/2
            emit(status="done", seed=seed, name=name,
                 rmse=rmse(pred,future), persistence=rmse(decode(z),future),
                 truth_static=rmse(current,future), target_readout=rmse(decode(net(y)),future),
                 branch_r2=score(branch,v[:2048]), r2=score(pred,future))
