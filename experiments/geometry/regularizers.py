"""EXP-012 adapters. Formula references and scope in the experiment wiki."""
import math
import torch



def vicreg(a, b):
    def spread(x):
        var = (1-(x.var(0)+1e-4).sqrt()).relu().mean()
        centered = x-x.mean(0)
        c = centered.T @ centered / (len(x)-1)
        return var, (c-torch.diag(c.diag())).square().sum()/x.shape[1]

    va, ca = spread(a)
    vb, cb = spread(b)
    return 25*(a-b).square().mean()+12.5*(va+vb)+ca+cb


def sigreg(z, seed, step):
    dirs = torch.randn(z.size(1), 64, generator=torch.Generator(device=z.device).manual_seed(
        500000+seed*1000+step), device=z.device)
    proj = z @ torch.nn.functional.normalize(dirs, dim=0)
    t = torch.linspace(-5, 5, 17, device=z.device)
    phi = (-t.square()/2).exp()
    angle = proj[:, :, None]*t
    err = (angle.cos().mean(0)-phi).square()+angle.sin().mean(0).square()
    d = len(z)*torch.trapezoid(err*phi, t).mean()
    zero = len(z)*torch.trapezoid((1-phi).square()*phi, t)
    return d, zero


def supply(h, z, d, zero):
    # SADL eqs. 2-9. Cholesky whitening gives the same canonical correlations.
    h, z = h.double(), z.detach().double()
    n, width = h.shape
    assert n > width and h.shape == z.shape
    eye = torch.eye(width, device=h.device, dtype=h.dtype)
    gamma, rho, eps = 9., 1e-3, 1e-8
    denom = width*math.log1p(gamma)

    def stats(x):
        centered = x-x.mean(0)
        c = centered.T @ centered/n
        exc = torch.logdet(eye+gamma*c/x.square().mean().clamp_min(eps))/denom
        lower = torch.linalg.cholesky(c+rho*c.diag().mean().clamp_min(eps)*eye)
        return centered, exc, lower

    x, eh, lh = stats(h)
    y, ez, lz = stats(z)
    cross = torch.linalg.solve_triangular(lh, x.T @ y/n, upper=False)
    k = torch.linalg.solve_triangular(lz, cross.T, upper=False)
    transmission = torch.logdet(eye+gamma*k.T @ k)/denom
    capacity = torch.minimum(eh, transmission).clamp_min(0)
    demand = ((1-d.detach()/zero).clamp(0,1)*ez.clamp_min(0)).sqrt()
    return torch.log((demand+eps)/(capacity+eps)).relu().square().float()


def auxiliary(name, h, target, proj, seed, step):
    if name == "vicreg":
        return .04*vicreg(proj(h), proj(target))
    z = proj(h)
    d, zero = sigreg(z, seed, step)
    if name == "sigreg":
        return .03*d
    assert name == "sadl"
    return .03*d + .01*supply(h,z,d,zero)


def checks():
    torch.manual_seed(99)
    z = torch.randn(256, 32, device="cuda", requires_grad=True)
    d, zero = sigreg(z, 40, 0)
    torch.testing.assert_close(sigreg(z*0, 40, 0)[0], zero)
    assert d < zero
    h = (z.detach()+8).requires_grad_()
    penalty = supply(h,z,d,zero)
    assert penalty > 0
    torch.testing.assert_close(supply(h*2,z,d,zero), penalty)
    penalty.backward()
    assert z.grad is None and torch.isfinite(h.grad).all() and h.grad.norm() > 0
    assert vicreg(z,z) < vicreg(z,z*0)
