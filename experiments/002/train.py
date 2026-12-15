"""Matched target-noise experiment. See wiki experiment 002 for hypotheses."""
import hashlib
import json
import sys
import time

import torch
from torch import nn

device = "cuda"
axis = torch.arange(16, device=device)
pixels = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1)
conditions = ("copy", "redraw", "shift")


def digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()


def stream(seed, split):
    return torch.Generator(device=device).manual_seed(100 * seed + split)


def sample(n, rng, paired=False):
    def uniform(*shape):
        return torch.rand(*shape, generator=rng, device=device)

    p = 3.5 + 8 * uniform(n, 2)
    v = 2 * uniform(n, 2) - 1
    noise = 0.4 * uniform(n, 4, 16, 16)
    if paired:
        p, noise = p.repeat(2, 1), noise.repeat(2, 1, 1, 1)
        v = torch.cat((v, -v))
    pos = torch.stack((p-v, p, p+v), 1)
    dot = (-(pixels - pos[:, :, None, None]).square().sum(-1) / 1.5).exp()
    return dot, noise, pos, v


def views(batch, mode):
    dot, noise, _, _ = batch
    slots = {"copy": (1, 2), "redraw": (3, 2), "shift": (3, 1)}
    return dot[:, :2] + noise[:, :2], dot[:, 1:] + noise[:, slots[mode]]


def check_views(seed):
    batch = sample(256, stream(seed, 1))
    dot, noise, pos, v = batch
    assert torch.allclose(pos[:, 2] - pos[:, 1], v, atol=1e-5)
    a, b, c, d = noise.unbind(1)
    hashes = set()
    for mode, first, last in zip(conditions, [b, d, d], [c, c, b]):
        x, y = views(batch, mode)
        hashes.add(digest(x))
        torch.testing.assert_close(y - torch.stack((first, last), 1), dot[:, 1:])
        assert torch.equal(x[:, 1], y[:, 0]) == (mode == "copy")
    assert len(hashes) == 1
    return hashes.pop()


def split_data(seed, split):
    batch = sample(2048, stream(seed, split), paired=True)
    x, _ = views(batch, "copy")
    _, _, pos, v = batch
    assert torch.equal(x[:2048, 1], x[2048:, 1])
    assert torch.equal(v[:2048], -v[2048:])
    assert torch.equal(pos[:2048, 1], pos[2048:, 1])
    assert (pos[:, 1] - pos[:, 0] - v).abs().max() < 1e-5
    return x, torch.cat((pos[:, 2], v), 1)


def controls(data):
    x, labels = data
    center = (x[..., None] * pixels).sum((2, 3)) / x.sum((2, 3))[..., None]
    v = labels[:, 2:]
    error = center[:, 1] - center[:, 0] - v
    return float((1 - error.square().mean(0) / v.var(0, unbiased=False)).mean())


@torch.no_grad()
def evaluate(encoder, fit, test_data):
    inputs, y = fit
    samples, truth = test_data
    train, test = encoder(inputs), encoder(samples)
    x = train - train.mean(0)
    p = torch.linalg.svdvals(x).square()
    p = p / p.sum().clamp_min(1e-20)
    rank = torch.exp(-torch.special.xlogy(p, p).sum()) if p.sum() else 0.
    gram = x.T @ x
    reg = 1e-3 * gram.diag().mean().clamp_min(1e-8)
    w = torch.linalg.solve(gram + reg * torch.eye(x.size(1), device=device),
                           x.T @ (y - y.mean(0)))
    pred = (test - train.mean(0)) @ w + y.mean(0)
    r2 = 1 - (pred - truth).square().mean(0) / truth.var(0, unbiased=False)
    return dict(rank=float(rank), std=float(train.std(0).mean()),
                position_r2=float(r2[:2].mean()), speed_r2=float(r2[2:].mean()))


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def run(seed, mode, splits, expected):
    start = time.monotonic()
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(512, 128), nn.GELU(),
                            nn.Linear(128, 32)).to(device)
    predictor = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)).to(device)
    opt = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=.002)
    fit, dev, test = splits
    rng = stream(seed, 1)
    initial = evaluate(encoder, fit, test)
    hashes = hashlib.sha256()
    for step in range(300):
        x, y = views(sample(256, rng), mode)
        if step == 0:
            assert digest(x) == expected
        hashes.update(x.cpu().numpy().tobytes())
        z = encoder(x)
        with torch.no_grad():
            target = encoder(y)
        error = (predictor(z) - target).square().mean()
        penalty = (.5 - (z.var(0) + 1e-4).sqrt()).relu().mean()
        loss = error + penalty
        if not torch.isfinite(loss):
            raise FloatingPointError((seed, mode, step))
        opt.zero_grad()
        loss.backward()
        opt.step()
    final = evaluate(encoder, fit, test)
    development = evaluate(encoder, fit, dev)
    emit(status="done", seed=seed, mode=mode, initial=initial, final=final,
         dev=development, train_hash=hashes.hexdigest(), seconds=time.monotonic()-start)
    return hashes.hexdigest()


def main():
    emit(status="environment", commit=sys.argv[1], gpu=torch.cuda.get_device_name(),
         torch=torch.__version__, cuda=torch.version.cuda)
    for seed in range(10, 15):
        first = check_views(seed)
        splits = [split_data(seed, i) for i in (2, 3, 4)]
        hashes = [digest(x) for x, _ in splits]
        assert len(set(hashes)) == 3
        emit(status="checked", seed=seed, split_hashes=hashes,
             centroid_r2=controls(splits[2]))
        if sys.argv[2] == "check":
            continue
        seen = set()
        for mode in conditions:
            emit(status="start", seed=seed, mode=mode)
            seen.add(run(seed, mode, splits, first))
            assert len(seen) == 1


if __name__ == "__main__":
    main()
