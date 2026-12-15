"""EXP-003. Run through run.sh, which stages EXP-002 as base.py."""
import hashlib
import io
import sys
import time
from pathlib import Path

import torch
from torch import nn
from base import check_views, digest, emit, sample, split_data, stream, views

OUT = Path("/out")
STEPS = 300


def encoder(kind):
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 32))
    return nn.Sequential(
        nn.Conv2d(2, 16, 3, padding=1), nn.GELU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
        nn.Flatten(), nn.Linear(1024, 32))


def score(pred, v):
    return float((1 - (pred-v).square().mean(0) / v.var(0, unbiased=False)).mean())


def update(opt, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite training loss")
    opt.zero_grad()
    loss.backward()
    opt.step()


def fit_encoder(net, task, seed):
    head = nn.Sequential(nn.Linear(32, 64), nn.GELU(),
                         nn.Linear(64, 32 if task == "jepa" else 2)).cuda()
    opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=.002)
    rng = stream(seed, 1)
    h = hashlib.sha256()
    for _ in range(STEPS):
        batch = sample(256, rng)
        x, y = views(batch, "copy")
        h.update(x.cpu().numpy().tobytes())
        z = net(x)
        if task == "jepa":
            with torch.no_grad():
                target = net(y)
            loss = (head(z)-target).square().mean() + (.5-(z.var(0)+1e-4).sqrt()).relu().mean()
        else:
            loss = (head(z)-batch[-1]).square().mean()
        update(opt, loss)
    return head, opt.state_dict(), h.hexdigest()


def fit_probes(z, v, seed):
    mu = z.mean(0)
    x = z - mu
    gram = x.T @ x
    reg = 1e-3 * gram.diag().mean().clamp_min(1e-8)
    w = torch.linalg.solve(gram + reg * torch.eye(x.size(1), device=z.device),
                           x.T @ (v-v.mean(0)))
    scale = x.std(0).clamp_min(1e-6)
    x = x / scale
    torch.manual_seed(seed+10000)
    probe = make_probe(x.size(1))
    opt = torch.optim.AdamW(probe.parameters(), lr=.002)
    rng = stream(seed, 5)
    for _ in range(STEPS):
        idx = torch.randint(len(x), (256,), device=x.device, generator=rng)
        update(opt, (probe(x[idx])-v[idx]).square().mean())
    return dict(mu=mu, scale=scale, w=w, bias=v.mean(0), probe=probe.state_dict(),
                probe_optimizer=opt.state_dict())


def make_probe(width):
    return nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 2)).cuda()


@torch.no_grad()
def test(state, data):
    x, labels = data
    kind, task = state["kind"], state["task"]
    net = nn.Flatten() if kind == "raw" else encoder(kind).cuda()
    net.load_state_dict(state["encoder"])
    z = net.eval()(x)
    v = labels[:, 2:]
    probe = make_probe(z.size(1))
    probe.load_state_dict(state["probe"])
    centered = z - state["mu"]
    result = dict(linear=score(centered @ state["w"] + state["bias"], v),
                  nonlinear=score(probe.eval()(centered / state["scale"]), v))
    if task == "supervised":
        head = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 2)).cuda()
        head.load_state_dict(state["head"])
        result["direct"] = score(head.eval()(z), v)
    return result


def run(seed, kind, task, fit, evaluation, commit):
    start = time.monotonic()
    name = f"{seed}-{kind}-{task}"
    emit(status="start", name=name)
    torch.manual_seed(seed)
    net = nn.Flatten() if kind == "raw" else encoder(kind).cuda()
    initial = digest(torch.nn.utils.parameters_to_vector(net.parameters()).detach()) if kind != "raw" else None
    state = dict(seed=seed, kind=kind, task=task, commit=commit)
    train_hash = None
    if task in ("supervised", "jepa"):
        head, opt, train_hash = fit_encoder(net, task, seed)
        state.update(head=head.state_dict(), optimizer=opt)
    with torch.no_grad():
        z = net.eval()(fit[0])
    state.update(encoder=net.state_dict(), **fit_probes(z, fit[1][:, 2:], seed))
    expected = test(state, evaluation)
    path = OUT / (name + ".pt")
    with path.open("xb") as f:
        torch.save(state, f)
    blob = path.read_bytes()
    restored = test(torch.load(io.BytesIO(blob), weights_only=True), evaluation)
    for key in expected:
        assert abs(expected[key]-restored[key]) < 1e-6
    emit(status="done", name=name, seed=seed, kind=kind, task=task, init_hash=initial,
         train_hash=train_hash, sha256=hashlib.sha256(blob).hexdigest(),
         seconds=time.monotonic()-start, **restored)
    return initial, train_hash


def main(commit, mode):
    emit(status="env", commit=commit, torch=str(torch.__version__),
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    for seed in range(20, 25):
        check_views(seed)
        fit, evaluation = [split_data(seed, i) for i in (2, 4)]
        hashes = [digest(x) for x, _ in (fit, evaluation)]
        assert hashes[0] != hashes[1]
        emit(status="checked", seed=seed, splits=hashes)
        if mode == "check":
            for kind in ("mlp", "cnn"):
                assert encoder(kind).cuda()(fit[0][:8]).shape == (8, 32)
            continue
        run(seed, "raw", "pixels", fit, evaluation, commit)
        inputs = set()
        for kind in ("mlp", "cnn"):
            initial = set()
            for task in ("random", "jepa", "supervised"):
                init, training = run(seed, kind, task, fit, evaluation, commit)
                initial.add(init)
                if training:
                    inputs.add(training)
                assert len(initial) == 1 and len(inputs) <= 1


if __name__ == "__main__":
    main(*sys.argv[1:])
