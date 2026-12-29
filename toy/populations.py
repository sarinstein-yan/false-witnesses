"""Fixed evaluation sets. Each dataset has a private random stream shared across models."""

from dataclasses import dataclass, replace

import torch

from .task import episodes, pack, two_step


@dataclass
class Inputs:
    f: torch.Tensor
    g: torch.Tensor
    x: torch.Tensor
    h: torch.Tensor

    def select(self, index):
        return Inputs(self.f[index], self.g[index], self.x[index], self.h[index])

    @property
    def answers(self):
        return self.g.gather(1, self.f)

    @property
    def y(self):
        return self.answers.gather(1, self.x[:, None]).flatten()

    @property
    def yh(self):
        return self.g.gather(1, self.h[:, None]).flatten()

    def bare(self):
        return replace(self, h=torch.full_like(self.x, self.f.size(1)))

    def tokens(self, run):
        return pack(
            self.f,
            self.g,
            self.x,
            self.h,
            two_step(run.n),
            run.order,
            run.layout,
            run.n,
            run.variant == "separate",
        )


def stream(index, device):
    return torch.Generator(device=device).manual_seed(60000 + index)


def natural(size, n, device, index=0):
    f, g, x, _, _, h = episodes(size, stream(index, device), n)
    return Inputs(f, g, x, h)


def equal(size, n, device, index=1):
    """Appendix D. Every entity has the same answer in both arms."""
    rng = stream(index, device)

    def draw(high, *shape):
        return torch.randint(high, (size, *shape), generator=rng, device=device)

    i = torch.arange(size, device=device)
    x, h = draw(n), draw(n)
    j = (x + 1 + draw(n - 1)) % n
    r = (h + 1 + draw(n - 1)) % n
    # Sample on [0, n-2), then skip the two forbidden symbols.
    f = draw(n - 2, n)
    f += (f >= torch.minimum(h, r)[:, None]).long()
    f += (f >= torch.maximum(h, r)[:, None]).long()
    f[i, j] = r
    witness = f.clone()
    witness[i, j] = h
    g = draw(n, n)
    g[i, r] = g[i, h]
    g[i, f[i, x]] = (g[i, h] + 1 + draw(n - 1)) % n
    a, b = Inputs(f, g, x, h), Inputs(witness, g, x, h)
    assert torch.equal(a.answers, b.answers) and (a.y != a.yh).all()
    return a, b, j


def other_edits(size, n, device):
    """One arbitrary f record, or an unused g entry. Keep only answer conflicts."""
    rng = stream(2, device)

    def draw(high, *shape):
        return torch.randint(high, (size, *shape), generator=rng, device=device)

    i = torch.arange(size, device=device)
    x, h = draw(n), draw(n)
    f = (h[:, None] + 1 + draw(n - 1, n)) % n
    g = draw(n, n)
    base = Inputs(f, g, x, h)
    conflict = base.y != base.yh
    j = (x + 1 + draw(n - 1)) % n
    changed = f.clone()
    changed[i, j] = h
    same = (base.select(conflict), replace(base, f=changed).select(conflict))

    available = torch.ones_like(f, dtype=torch.bool)
    available.scatter_(1, f, False)
    available[i, h] = False
    available &= g != h[:, None]
    keep = conflict & available.any(1)
    s = torch.rand(g.shape, generator=rng, device=device).masked_fill(~available, -1).argmax(1)
    edit, sham = g.clone(), g.clone()
    edit[i, s] = h
    # A third symbol, distinct from h and the original value.
    shift = ((g[i, s] - h) % n + draw(n - 2)) % (n - 1)
    sham[i, s] = (h + 1 + shift) % n
    symbol = tuple(replace(base, g=t).select(keep) for t in (sham, edit))
    return same, symbol


def query_donors(size, n, device):
    a = natural(size, n, device, 3)
    valid = (a.answers != a.y[:, None]) & (a.answers != a.yh[:, None])
    rand = torch.rand(valid.shape, generator=stream(4, device), device=device)
    x = rand.masked_fill(~valid, -1).argmax(1)
    return a, replace(a.bare(), x=x), valid.any(1)


def crossed(size, n, device):
    """Key donor changes j's company. Value donor changes only j's country."""
    a, b, j = equal(size, n, device, 5)
    i = torch.arange(size, device=device)
    valid = torch.arange(n, device=device)[None, :]
    mask = (valid != a.y[:, None]) & (valid != a.yh[:, None])
    third = (
        torch.rand(mask.shape, generator=stream(6, device), device=device).masked_fill(~mask, -1).argmax(1)
    )
    g = a.g.clone()
    g[i, a.f[i, j]] = third
    g[i, a.h] = third
    return a, b, replace(a, g=g), j, third


def routes(size, n, device):
    """Select examples with four distinct answers across two g tables."""
    a = natural(size, n, device, 7)
    b = replace(a, g=torch.randint(n, a.g.shape, generator=stream(8, device), device=device))
    values = torch.stack([a.y, a.yh, b.y, b.yh], 1).sort(1).values
    keep = (values.diff(dim=1) != 0).all(1)
    return a.select(keep), b.select(keep)


def observer(a, alpha=None):
    """Appendix F. Uniform entity prior, with ties split among the most likely answers."""
    n = a.f.size(1)
    w = torch.ones_like(a.f, dtype=torch.float)
    if alpha is not None:
        w += (n * alpha - 1) / (1 - alpha) * (a.f == a.h[:, None])
    mass = torch.zeros_like(w).scatter_add_(1, a.answers, w)
    modes = mass == mass.amax(1, keepdim=True)
    return modes / modes.sum(1, keepdim=True)
