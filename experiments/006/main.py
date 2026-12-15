"""Paired ZCA comparison with disjoint probe streams on saved encoders."""
import hashlib
import io
import json
import sys
import time
from pathlib import Path
import torch
from base import digest, emit, split_data
from previous import encoder
from dynamics import probe_scores

manifest = {(r["seed"], r["step"]): r["sha256"] for r in
            map(json.loads, Path("experiments/005/events.jsonl").read_text().splitlines())
            if r["status"] == "done"}


def whiten(x, y):
    a = x.double()
    mu = a.mean(0)
    a = a - mu
    cov = a.T @ a / (len(a)-1)
    val, vec = torch.linalg.eigh(cov)
    transform = (vec * (val.clamp_min(0)+1e-5*val.mean()).rsqrt()) @ vec.T
    assert torch.isfinite(transform).all()
    return (a @ transform).float(), ((y.double()-mu) @ transform).float()


def main():
    start = time.monotonic()
    emit(status="env", commit=sys.argv[1], gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda)
    for seed in range(30, 35):
        fit, test = [split_data(seed, i) for i in (21, 22)]
        emit(status="split", seed=seed, hashes=[digest(d[0]) for d in (fit, test)])
        for step in (0, 25, 300):
            blob = Path("/weights", f"{seed}-baseline-{step}.pt").read_bytes()
            assert hashlib.sha256(blob).hexdigest() == manifest[seed, step]
            state = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
            net = encoder("cnn").cuda().eval().requires_grad_(False)
            net.load_state_dict(state["encoder"])
            x, y = net(fit[0]), net(test[0])
            for name, (a, b) in (("raw", (x, y)), ("zca", whiten(x, y))):
                emit(status="done", seed=seed, step=step, name=name,
                     **probe_scores(a, b, fit[1][:, 2:], test[1][:, 2:], seed+100))
    emit(status="end", seconds=time.monotonic()-start)


if __name__ == "__main__":
    main()
