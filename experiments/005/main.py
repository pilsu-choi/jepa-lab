"""EXP-005. Observe a fixed training path without changing its random stream."""
import hashlib
import io
import sys
import time
from pathlib import Path
import torch
from torch import nn
from base import sample, stream, views, split_data, emit, digest
from previous import encoder, fit_probes, make_probe, score, update

STEPS = (0, 1, 5, 10, 25, 50, 100, 200, 300)


def data(seed):
    fit, test = (split_data(seed, i) for i in (2, 4))
    hashes = [digest(d[0]) for d in (fit, test)]
    assert hashes[0] != hashes[1]
    emit(status="split", seed=seed, hashes=hashes)
    return fit, test


def probe_scores(x, y, fit_v, test_v, seed):
    params = fit_probes(x, fit_v, seed)
    with torch.no_grad():
        net = make_probe(x.shape[1])
        net.load_state_dict(params["probe"])
        centered = y - params["mu"]
        return dict(linear=score(centered @ params["w"] + params["bias"], test_v),
                    nonlinear=score(net(centered / params["scale"]), test_v))


def measure(net, fit, test, seed):
    with torch.no_grad():
        x, y = net(fit[0]), net(test[0])
        a = x - x.mean(0)
        power = torch.linalg.svdvals(a.double()).square()
        p = power / power.sum()
        gram = a.T @ a
        reg = .001 * gram.diag().mean().clamp_min(1e-8)
        pos = fit[1][:, :2]
        w = torch.linalg.solve(gram + reg * torch.eye(32, device="cuda"), a.T @ (pos-pos.mean(0)))
        pred = (y-x.mean(0)) @ w + pos.mean(0)
        metrics = dict(position=score(pred, test[1][:, :2]), spectrum=p.tolist(),
                       rank=float(torch.exp(-torch.special.xlogy(p, p).sum())),
                       top2=float(p[:2].sum()), std=float(x.std(0).mean()))
    return dict(**metrics, **probe_scores(x, y, fit[1][:, 2:], test[1][:, 2:], seed))


def save(net, head, opt, seed, step, name):
    path = Path("/out", f"{seed}-{name}-{step}.pt")
    with path.open("xb") as f:
        torch.save(dict(encoder=net.state_dict(), head=head.state_dict(),
                        optimizer=opt.state_dict(), seed=seed, step=step, commit=sys.argv[1]), f)
    blob = path.read_bytes()
    restored = torch.load(io.BytesIO(blob), weights_only=True)
    assert all(torch.equal(restored["encoder"][k], v) for k, v in net.state_dict().items())
    return hashlib.sha256(blob).hexdigest()


def train(seed, fit, test, name="baseline", steps=STEPS, objective="both", post=None):
    torch.manual_seed(seed)
    net = encoder("cnn").cuda()
    head = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)).cuda()
    opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=.002)
    rng = stream(seed, 1)
    validation = views(sample(512, stream(seed, 6)), "copy")
    hashes = hashlib.sha256()
    for step in range(max(steps)+1):
        if step in steps:
            with torch.no_grad():
                prediction = float((head(net(validation[0]))-net(validation[1])).square().mean())
            emit(status="done", seed=seed, step=step, name=name, prediction=prediction,
                 sha256=save(net, head, opt, seed, step, name), inputs=hashes.hexdigest(),
                 **measure(net, fit, test, seed))
        if step == max(steps):
            break
        x, y = views(sample(256, rng), "copy")
        hashes.update(x.cpu().numpy().tobytes())
        z = net(x)
        with torch.no_grad():
            target = net(y)
        mse = (head(z)-target).square().mean()
        penalty = (.5-(z.var(0)+1e-4).sqrt()).relu().mean()
        loss = {"both": mse + penalty, "prediction": mse, "variance": penalty}[objective]
        update(opt, loss)
    if post:
        post(net, seed, name, fit, test)
    return hashes.hexdigest()


def execute(start_seed, experiment):
    start = time.monotonic()
    emit(status="env", commit=sys.argv[1], gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda)
    for seed in range(start_seed, start_seed+5):
        experiment(seed, *data(seed))
    emit(status="end", seconds=time.monotonic()-start)


if __name__ == "__main__":
    execute(30, train)
