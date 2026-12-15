import sys
import time
import torch
from base import emit, stream
from common import fixed, probe


def run_fixed(seed, exp):
    x, y, v, u, fit_v, test_v = fixed(seed, 41 if exp == "009" else 43)
    w = (v+1e-5*v.mean()).rsqrt()
    if exp == "009":
        masks = {"full": [], "drop_high": list(range(16, 32)), "drop_low": list(range(16))}
        for i in range(3):
            masks[f"random{i}"] = torch.randperm(32, generator=stream(seed, 60+i),
                                                  device="cuda")[:16].tolist()
        transforms = {}
        for name, indices in masks.items():
            weights = w.clone()
            weights[indices] = 0
            transforms[name] = u * weights
    elif exp in ("013", "013b"):
        from forecast import run
        run(exp == "013b")
    else:
        transforms = {"raw": torch.eye(32, device="cuda", dtype=u.dtype),
                      "pca": u, "pca_white": u*w, "zca": (u*w) @ u.T,
                      "ridge": (u*(v+.1*v.mean()).rsqrt()) @ u.T}
        torch.testing.assert_close(x @ u @ u.T, x)
    for name, matrix in transforms.items():
        a, b = x @ matrix, y @ matrix
        if exp == "009":
            assert int((a.square().sum(0) == 0).sum()) == len(masks[name])
        emit(status="done", seed=seed, name=name, r2=probe(a, b, fit_v, test_v, seed),
             removed=masks[name] if exp == "009" else [])


if __name__ == "__main__":
    start = time.monotonic()
    commit, exp = sys.argv[1:]
    emit(status="env", commit=commit, exp=exp, gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda)
    if exp in ("009", "010"):
        for seed in range(40, 45):
            run_fixed(seed, exp)
    elif exp in ("011", "012"):
        from learning import run
        run(exp, commit)
    elif exp in ("013", "013b"):
        from forecast import run
        run(exp == "013b")
    else:
        raise ValueError(exp)
    emit(status="end", seconds=time.monotonic()-start)
