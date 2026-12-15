import hashlib
import io
import json
from pathlib import Path
import torch
from previous import make_probe, update, score, encoder
from base import stream, emit, digest, split_data


def load_state(path, sha):
    blob = Path(path).read_bytes()
    assert hashlib.sha256(blob).hexdigest() == sha
    return torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")


def fixed(seed, split):
    manifest = map(json.loads, Path("experiments/007/events.jsonl").read_text().splitlines())
    row = next(r for r in manifest if r.get("name") == "both" and r["step"] == 300 and r["seed"] == seed)
    state = load_state(f"/runs/007/run-I1FFe2yc/{seed}-both-300.pt", row["sha256"])
    net = encoder("cnn").cuda().eval().requires_grad_(False)
    net.load_state_dict(state["encoder"])
    fit, test = (split_data(seed, i) for i in (split, split+1))
    emit(status="split", seed=seed, hashes=[digest(d[0]) for d in (fit, test)])
    a, b = net(fit[0]).double(), net(test[0]).double()
    mu = a.mean(0)
    x, y = a-mu, b-mu
    vals, axes = torch.linalg.eigh(x.T @ x / (len(x)-1))
    assert vals.min() > 0
    return x, y, vals, axes, fit[1][:, 2:], test[1][:, 2:]


def probe(x, y, fit_v, test_v, seed):
    # One scalar preserves differences in relative component scale.
    scale = x.square().mean().sqrt().clamp_min(1e-12)
    x, y = (x/scale).float(), (y/scale).float()
    torch.manual_seed(20000+seed)
    net = make_probe(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    rng = stream(seed, 55)
    for _ in range(300):
        idx = torch.randint(len(x), (256,), device="cuda", generator=rng)
        update(opt, (net(x[idx])-fit_v[idx]).square().mean())
    with torch.no_grad():
        return score(net(y), test_v)
