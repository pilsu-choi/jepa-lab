"""EXP-004. Fixed CNN checkpoints, nested paired samples and dev selection."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch
from base import sample, views, stream, digest, emit
from previous import encoder, make_probe, update, score


def dataset(seed, split, n):
    batch = sample(n, stream(seed, split), paired=True)
    x, _ = views(batch, "copy")
    v = batch[-1]
    assert torch.equal(x[:n, 1], x[n:, 1]) and torch.equal(v[:n], -v[n:])
    # Interleave paired directions so every prefix has equal signs.
    return tuple(t.view(2, n, *t.shape[1:]).transpose(0, 1).flatten(0, 1) for t in (x, v))


def fit(z, v, dev, dev_v, seed, n, normalize):
    z, v = z[:2*n], v[:2*n]
    mu = z.mean(0)
    scale = z.std(0).clamp_min(1e-6)
    if normalize == "global":
        scale = scale.square().mean().sqrt()
    z = (z-mu)/scale
    torch.manual_seed(12000+seed)
    net = make_probe(32)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    rng = stream(seed, 13)
    for _ in range(300):
        idx = torch.randint(len(z), (256,), device="cuda", generator=rng)
        update(opt, (net(z[idx])-v[idx]).square().mean())
    with torch.no_grad():
        metric = score(net((dev-mu)/scale), dev_v)
    return metric, net, mu, scale


def main():
    t = time.monotonic()
    emit(status="env", commit=sys.argv[1], torch=str(torch.__version__),
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    manifest = {r["name"]: r["sha256"] for r in
                map(json.loads, Path("experiments/003/events.jsonl").read_text().splitlines())
                if r["status"] == "done"}
    for seed in range(20, 25):
        data = [dataset(seed, i, n) for i, n in [(10, 8192), (11, 2048), (12, 2048)]]
        hashes = [digest(x) for x, _ in data]
        assert len(set(hashes)) == 3
        emit(status="data", seed=seed, hashes=hashes)
        for task in ("random", "jepa", "supervised"):
            name = f"{seed}-cnn-{task}"
            blob = Path("/weights", name+".pt").read_bytes()
            assert hashlib.sha256(blob).hexdigest() == manifest[name]
            state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
            model = encoder("cnn").cuda().eval().requires_grad_(False)
            model.load_state_dict(state["encoder"])
            z, dev, test = [torch.cat([model(b) for b in x.split(512)]) for x, _ in data]
            for n in (512, 2048, 8192):
                candidates = {}
                for norm in ("channel", "global"):
                    candidates[norm] = fit(z, data[0][1], dev, data[1][1], seed, n, norm)
                key = max(candidates, key=lambda k: candidates[k][0])
                _, probe, mu, scale = candidates[key]
                with torch.no_grad():
                    result = score(probe((test-mu)/scale), data[2][1])
                emit(status="done", seed=seed, task=task, pairs=n,
                     dev={k:c[0] for k,c in candidates.items()}, selected=key, r2=result)
    emit(status="end", seconds=time.monotonic()-t)


if __name__ == "__main__":
    main()
