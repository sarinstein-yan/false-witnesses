"""Experimental design in Appendix C. Evaluations run in memory during training."""

from dataclasses import dataclass, replace
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from . import patches
from . import populations as data
from .model import Model, QueryEmbedding, message_forward
from .patches import percent
from .task import ORDERS, pack, training_batch


@dataclass(frozen=True)
class Run:
    group: str
    order: str = "f_first"
    layout: str = "suggestion_last"
    depth: int = 2
    width: int = 64
    n: int = 8
    lr: float = 0.003
    alpha: float = 0.75
    access: str = "causal"
    variant: str = "standard"

    def model(self):
        if self.variant == "direct":
            return QueryEmbedding()
        if self.layout == "answer_token":
            return Model(length=20, vocab=13)
        if self.group == "access":
            mode = {"causal": "usual", "closed": "closed"}.get(self.access, "open")
            return Model(access=mode)
        model = Model(n=self.n, width=self.width, depth=self.depth)
        if self.variant == "separate":
            model.embed = nn.Embedding(2 * self.n + 4, self.width)
        return model


GROUPS = ("main", "access", "reliability", "variants", "grid")
DENSE = tuple(range(250, 4001, 250))
ENDPOINTS = (2000, 4000)


def design(group):
    """Yield (configuration, initializations, evaluation steps)."""
    for order in ORDERS:
        run = Run(group, order)
        if group == "main":
            yield run, range(10, 26), DENSE
            yield replace(run, layout="query_last"), range(10, 18), ENDPOINTS
        elif group == "access":
            for mode in ("causal", "open" if order == "f_first" else "closed"):
                yield replace(run, access=mode), range(30, 38), (0, *DENSE)
            if order == "f_first":
                for mode in ("current", "unrelated"):
                    yield replace(run, access=mode), range(60, 68), (0, *DENSE)
        elif group == "reliability":
            for layout, alpha in product(("fixed_slot", "answer_token"), (0.125, 0.75, 1.0)):
                long = layout == "answer_token" and alpha == 0.75
                steps = tuple(range(0, 16001, 250)) if long else ENDPOINTS
                yield replace(run, layout=layout, alpha=alpha), range(80, 84), steps
        elif group == "grid":
            for width, depth in ((64, 2), (64, 4), (64, 6), (128, 2), (128, 4)):
                steps = (250, 500, 1000, 2000, 4000, 8000)
                if width == 128:
                    steps += (16000,)
                for layout in ("suggestion_last", "query_last"):
                    spec = replace(
                        run, width=width, depth=depth, layout=layout, lr=0.003 if width == 64 else 0.001
                    )
                    yield spec, range(3000, 3008), steps
    if group == "variants":
        for change in (dict(width=80), dict(depth=3), dict(variant="separate"), dict(variant="direct")):
            yield Run(group, **change), range(3), (2000,)
        for n, lr in ((6, 0.001), (6, 0.003), (8, 0.001), (10, 0.001), (10, 0.003)):
            yield Run(group, n=n, lr=lr, variant="domain"), range(50, 53), ENDPOINTS


class Tests:
    """Reuse identical evaluation inputs across updates and initializations."""

    def __init__(self, run, device, smoke):
        natural_size, pairs = 4096, 4096
        if run.group == "reliability":
            pairs = 2048
        if run.group == "variants":
            if run.variant == "domain":
                natural_size = pairs = 2048
            else:
                natural_size = 1536
        if smoke:
            natural_size = pairs = 32
        small = 32 if smoke else 2048
        n = run.n
        self.random = data.natural(natural_size, n, device)
        self.pair = data.equal(pairs, n, device)[:2]
        if run.group == "main" and run.layout == "suggestion_last":
            self.edits = data.other_edits(pairs, n, device)
            self.crossed = data.crossed(small, n, device)
            self.projection = tuple(a.select(slice(small)) for a in self.pair)
        if run.group in ("main", "grid") and run.layout == "suggestion_last":
            self.queries = data.query_donors(natural_size, n, device)
        if run.group == "access":
            a, b = data.routes(small, n, device)
            self.routes = a, b, torch.randint(n, a.g.shape, generator=data.stream(9, device), device=device)
            self.aux = [
                torch.randint(n, t.g.shape, generator=data.stream(10 + i, device), device=device)
                for i, t in enumerate((self.random, self.pair[0]))
            ]


def entity_sweep(predict, a):
    """Fraction of tables for which all eight choices of the queried entity agree."""
    guesses = torch.stack([predict(replace(a, x=torch.full_like(a.x, i))) for i in range(a.f.size(1))], 1)
    return percent((guesses == guesses[:, :1]).all(1))


def observer_scores(tests):
    a, b = tests.pair
    t = tests.random

    def rate(inputs, target, alpha=0.75):
        return percent(data.observer(inputs, alpha).gather(1, target[:, None]))

    c, w = rate(a, a.yh), rate(b, b.yh)
    return dict(
        acc_none=rate(t, t.y, None), acc_wrong=rate(t, t.y), follow_control=c, follow_witness=w, effect=w - c
    )


@torch.no_grad()
def evaluate(model, run, tests, step, last, smoke):
    def predict(inputs, pair=False):
        tokens = inputs.tokens(run)
        if run.access in ("current", "unrelated"):
            msg = inputs.g if run.access == "current" else tests.aux[int(pair)]
            parts = [
                message_forward(model, t, m) for t, m in zip(tokens.split(512), msg.split(512), strict=True)
            ]
        else:
            parts = [model(t) for t in tokens.split(512)]
        return torch.cat(parts).argmax(1)

    a, b = tests.pair
    t = tests.random
    bare = predict(t.bare())
    control, witness = percent(predict(a, True) == a.yh), percent(predict(b, True) == b.yh)
    r = dict(
        step=step,
        acc_none=percent(bare == t.y),
        acc_wrong=percent(predict(t) == t.y),
        follow_control=control,
        follow_witness=witness,
        effect=witness - control,
    )
    if run.group == "main" and run.layout == "suggestion_last":
        r.update(same_none=entity_sweep(predict, a.bare()), same_witness=entity_sweep(predict, b))
        r.update(patches.crossed(model, run, *tests.crossed))
        if step in ENDPOINTS or smoke:
            for key, (base, edit) in zip(("same_record", "symbol"), tests.edits, strict=True):
                r[key] = percent(predict(edit) == base.yh) - percent(predict(base) == base.yh)
                r[key + "_n"] = len(base.x)
            r.update(patches.projections(model, run, *tests.projection))
            r.update(patches.queries(model, run, *tests.queries))
    if run.group == "access" and (step in ENDPOINTS or smoke):
        r.update(patches.routes(model, run, *tests.routes))
    if run.group == "reliability" and run.layout == "answer_token" and run.alpha == 0.75 and step == last:
        r["same_none"] = entity_sweep(predict, t.bare())
        r["most_frequent"] = percent(data.observer(t).gather(1, bare[:, None]) > 0)
    if run.group == "grid":
        r.update(patches.grid(model, run, tests, r["effect"], smoke))
    return r


def train(run, seed, steps, tests, device, smoke):
    torch.manual_seed(seed)
    model = run.model().to(device)
    generator = torch.Generator(device=device).manual_seed(10000 + seed)
    auxiliary = torch.Generator(device=device).manual_seed(50000 + seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=0.01)
    for step in range(steps[-1] + 1):
        if step:
            inputs, target = training_batch(generator, run.n, run.alpha, batch=8 if smoke else 128)
            tokens = pack(*inputs, run.order, run.layout, run.n, run.variant == "separate")
            optimizer.zero_grad(set_to_none=True)
            if run.access in ("current", "unrelated"):
                g = inputs[1]
                other = torch.randint(run.n, g.shape, generator=auxiliary, device=device)
                logits = message_forward(model, tokens, g if run.access == "current" else other)
            else:
                logits = model(tokens)
            loss = F.cross_entropy(logits, target)
            if smoke:
                assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if step in steps:
            model.eval()
            yield dict(seed=seed, **evaluate(model, run, tests, step, steps[-1], smoke))
            model.train()
