import torch


def whiten(x, y):
    a = x.double()
    mu = a.mean(0)
    a = a - mu
    cov = a.T @ a / (len(a)-1)
    val, vec = torch.linalg.eigh(cov)
    transform = (vec * (val.clamp_min(0)+1e-5*val.mean()).rsqrt()) @ vec.T
    assert torch.isfinite(transform).all()
    return (a @ transform).float(), ((y.double()-mu) @ transform).float()
