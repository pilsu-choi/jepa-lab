"""Equal-width PCA subspace comparison with disjoint probe streams on saved encoders."""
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
            map(json.loads, Path("experiments/007/events.jsonl").read_text().splitlines())
            if r.get("name") == "both"}


def main():
    start = time.monotonic()
    emit(status="env", commit=sys.argv[1], gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda)
    for seed in range(40, 45):
        fit, test = [split_data(seed, i) for i in (31, 32)]
        emit(status="split", seed=seed, hashes=[digest(d[0]) for d in (fit, test)])
        for step in (0, 300):
            blob = Path("/weights", f"{seed}-both-{step}.pt").read_bytes()
            assert hashlib.sha256(blob).hexdigest() == manifest[seed, step]
            state = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
            net = encoder("cnn").cuda().eval().requires_grad_(False)
            net.load_state_dict(state["encoder"])
            x, y = net(fit[0]), net(test[0])
            mu = x.double().mean(0)
            centered = x.double()-mu
            values, axes = torch.linalg.eigh(centered.T @ centered)
            assert values.min() > 0
            share = float(values[:16].sum()/values.sum())
            for name, basis in (("low", axes[:, :16]), ("high", axes[:, 16:])):
                a = (centered @ basis).float()
                b = ((y.double()-mu) @ basis).float()
                emit(status="done", seed=seed, step=step, name=name, share=share,
                     **probe_scores(a, b, fit[1][:, 2:], test[1][:, 2:], seed+200))
    emit(status="end", seconds=time.monotonic()-start)


if __name__ == "__main__":
    main()
