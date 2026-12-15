"""Two-frame JEPA pilot. The labels are used only for evaluation."""
import argparse
import json
import torch
from torch import nn

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)
grid = torch.arange(16, device=device)
pixels = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1)
times = torch.arange(3, device=device)[None, :, None]


def sample(n, static):
    start = torch.rand(n, 1, 2, device=device) * 8 + 3.5
    speed = torch.rand(n, 1, 2, device=device) * 2 - 1
    pos = start + times * speed
    dist = (pixels - pos[:, :, None, None]).square().sum(-1)
    noise = torch.rand_like(dist)
    background = noise[:, :1] if static else noise
    frames = (-dist / 1.5).exp() + 0.4 * background
    return frames, torch.cat([pos[:, 2], speed[:, 0]], 1)


@torch.no_grad()
def evaluate(encoder, static):
    frames, labels = sample(4096, static)
    z = encoder(frames[:, :2])
    train, test = z.chunk(2)
    y, truth = labels.chunk(2)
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


def run(static, weight):
    torch.manual_seed(args.seed)
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(512, 128), nn.GELU(),
                            nn.Linear(128, 32)).to(device)
    predictor = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)).to(device)
    opt = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=.002)
    for step in range(args.steps + 1):
        if step in (0, args.steps):
            print(json.dumps(dict(seed=args.seed, step=step, static=static,
                                  weight=weight, device=device, torch=torch.__version__,
                                  **evaluate(encoder, static)), allow_nan=False), flush=True)
        if step == args.steps:
            break
        frames, _ = sample(256, static)
        z = encoder(frames[:, :2])
        with torch.no_grad():
            target = encoder(frames[:, 1:])
        error = (predictor(z) - target).square().mean()
        penalty = (.5 - (z.var(0) + 1e-4).sqrt()).relu().mean()
        opt.zero_grad()
        (error + weight * penalty).backward()
        opt.step()


for static in (False, True):
    for weight in (0., 1.):
        run(static, weight)
