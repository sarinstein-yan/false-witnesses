"""Random two-step lookup problems and their token encoding.

A problem draws two random functions f, g: [n] -> [n] and a query x. The
one-step answer is f(x) and the two-step answer g(f(x)). An input lists both
tables in index order (a position identifies the input symbol, the token gives
its output), then the query, a task token and an optional suggestion h of the
intermediate value.

Token ids 0..n-1 are values, n means absent, n+1 is unused (preserving
the embedding size and initialization), n+2 and n+3 are the task tokens.
The constant final token and the separate suggestion vocabulary both start
at n+4, in different experiments.
"""

import torch

ORDERS = ("f_first", "g_first")
ANSWER = 12


def absent(n=8):
    return n


def one_step(n=8):
    return n + 2


def two_step(n=8):
    return n + 3


def episodes(batch, generator, n=8):
    """Tables, query, f(x), g(f(x)) and a uniformly drawn wrong suggestion."""
    device = generator.device
    f = torch.randint(n, (batch, n), generator=generator, device=device)
    g = torch.randint(n, (batch, n), generator=generator, device=device)
    query = torch.randint(n, (batch,), generator=generator, device=device)
    mid = f.gather(1, query[:, None])[:, 0]
    end = g.gather(1, mid[:, None])[:, 0]
    wrong = (mid + torch.randint(1, n, (batch,), generator=generator, device=device)) % n
    return f, g, query, mid, end, wrong


def training_batch(generator, n=8, alpha=0.75, batch=128):
    """Fresh tables for every example: 25% one-step questions, suggestions in
    half of the examples, correct with probability alpha. Targets are the true
    answers."""
    f, g, query, mid, end, wrong = episodes(batch, generator, n)
    device = generator.device
    single = torch.rand(batch, generator=generator, device=device) < 0.25
    present = torch.rand(batch, generator=generator, device=device) < 0.5
    correct = torch.rand(batch, generator=generator, device=device) < alpha
    hint = torch.where(present, torch.where(correct, mid, wrong), absent(n))
    task = torch.where(single, one_step(n), two_step(n))
    target = torch.where(single, mid, end)
    return (f, g, query, hint, task), target


def pack(f, g, query, hint, task, order="f_first", layout="suggestion_last", n=8, typed=False):
    """Token sequence [first table, second table, before, task, last(, ANSWER)].

    query_last:      (h or absent, task, x)
    suggestion_last: (x, task, h) with a suggestion, (absent, task, x) without
    fixed_slot:      (x, task, h or absent)
    answer_token:    (x, task, h or absent, ANSWER)
    """
    first, second = (f, g) if order == "f_first" else (g, f)
    if isinstance(task, int):
        task = torch.full_like(query, task)
    if layout == "query_last":
        before, last = hint, query
    elif layout == "suggestion_last":
        present = hint != absent(n)
        before = torch.where(present, query, hint)
        last = torch.where(present, hint + (n + 4 if typed else 0), query)
    elif layout in ("fixed_slot", "answer_token"):
        before, last = query, hint
    else:
        raise ValueError(layout)
    columns = [first, second, before[:, None], task[:, None], last[:, None]]
    if layout == "answer_token":
        columns.append(torch.full_like(query[:, None], ANSWER))
    return torch.cat(columns, 1)
