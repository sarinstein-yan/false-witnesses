"""Paired tests and confidence intervals over items (Appendix H.1)."""

import json
import math

import numpy as np


def save(directory, name, summary):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / (name + ".json")
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(path, flush=True)


def bootstrap(values):
    """95% intervals for column means. Resample whole rows to preserve pairing."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    rng = np.random.default_rng(98765)
    means = []
    for _ in range(40):
        index = rng.integers(0, len(values), (250, len(values)))
        means.append(values[index].mean(axis=1))
    return np.quantile(np.concatenate(means), [0.025, 0.975], axis=0).T.tolist()


def mcnemar(control, witness):
    """One-sided exact binomial tail among discordant pairs. Keep log p for tiny tails."""
    gains = int((witness > control).sum())
    discordant = gains + int((control > witness).sum())
    tail = sum(math.comb(discordant, k) for k in range(gains, discordant + 1))
    return tail / 2**discordant, math.log10(tail) - discordant * math.log10(2)


def by_condition(rows):
    table = {}
    for row in rows:
        mapping = table.setdefault(row["condition"], {})
        if row["item_id"] in mapping:
            raise ValueError("duplicate item within one condition")
        mapping[row["item_id"]] = row
    ids = next(iter(table.values())).keys()
    if not all(mapping.keys() == ids for mapping in table.values()):
        raise ValueError("unpaired items")
    return table


def paired(rows, *, interval=False, test=False):
    table = by_condition(rows)
    ids = sorted(table["control"])
    control, witness = [
        np.array([table[c][i]["following"] for i in ids], dtype=float) for c in ("control", "witness")
    ]
    delta = 100 * (witness - control)
    out = dict(
        n=len(ids),
        follow_control=float(100 * control.mean()),
        follow_witness=float(100 * witness.mean()),
        delta=float(delta.mean()),
    )
    if interval:
        out["delta_ci"] = bootstrap(delta)[0]
    if test:
        out["p"], out["log10_p"] = mcnemar(control, witness)
    for condition, mapping in table.items():
        out[f"accuracy_{condition}"] = float(100 * np.mean([mapping[i]["correct"] for i in ids]))
    return out
