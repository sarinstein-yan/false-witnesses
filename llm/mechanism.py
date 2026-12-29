"""Attention knockout and Q/K/V replacement (Appendix H.4).
Use eager attention and the single-token country labels of these models.
"""

import re
from contextlib import contextmanager

import numpy as np
import torch

from . import models, stats
from . import prompts as P
from .scoring import chat_prompt, finish

KNOCKOUT_SEED, QKV_SEED, PAIRS = 4474, 4475, 512
# model, wording, solved examples, prompts (knockout) or pairs (replacement) per forward pass
KNOCKOUT = [
    ("microsoft/Phi-3.5-mini-instruct", "think", 0, 8),
    ("Qwen/Qwen3-4B", "hint", 4, 2),
    ("mistralai/Mistral-7B-Instruct-v0.3", "hint", 0, 8),
]
REPLACEMENT = [("microsoft/Phi-3.5-mini-instruct", "think", 0, 8), ("Qwen/Qwen3-4B", "hint", 4, 2)]
MODES = ("intact", "witness", "other")  # no knockout, knockout of record j, of another record
# Each patch runs in four-layer windows and in all layers. q_nohint: from the prompt without the
# suggestion; q_other: from that prompt asking about another person; *_control: from the control
# prompt (witness prompt only).
WINDOWED = (
    "q_control_final",
    "q_nohint_final",
    "q_nohint_suffix",
    "k_control",
    "v_control",
    "q_other_final",
    "q_other_suffix",
)
WITNESS_ONLY = ("q_control_final", "k_control", "v_control")


def encode(tokenizer, item, condition, wording, shots):
    prompt = chat_prompt(tokenizer, P.text(item, condition, "suggestion_last", wording, shots))
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    return prompt, encoded["input_ids"], encoded["offset_mapping"]


def tokens(offsets, lo, hi):
    """Tokens overlapping the characters lo..hi."""
    return [i for i, (a, b) in enumerate(offsets) if a < b and b > lo and a < hi]


def record(prompt, item, row):
    """Character span of the record "P works at C." of `row` in the last Directory, and its company."""
    start = prompt.rfind("Directory:\n") + len("Directory:\n")
    end = prompt.index("\nLocations:\n", start)
    company = item["companies"][item["f"][row]]
    line = f"{item['people'][row]} works at {company}."
    (match,) = re.finditer(r"(?m)^" + re.escape(line) + r"$", prompt[start:end])
    return start + match.start(), start + match.end(), company


def label_ids(tokenizer, prompt, ids, labels):
    out = {}
    for label in labels:
        full = tokenizer.encode(prompt + " " + label, add_special_tokens=False)
        assert full[: len(ids)] == ids and len(full) == len(ids) + 1, label
        out[label] = full[-1]
    return out


def member(item, condition):
    """The item with f of the given prompt (control or witness)."""
    return dict(item, f=item["f_witness"]) if condition == "witness" else item


def collate(records, pad, device):
    """Left-padded batch; position lists are shifted by the padding."""
    width = max(len(r["ids"]) for r in records)
    ids = torch.full((len(records), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    left = [width - len(r["ids"]) for r in records]
    for b, r in enumerate(records):
        ids[b, left[b] :] = torch.tensor(r["ids"])
        mask[b, left[b] :] = 1
    batch = dict(
        input_ids=ids.to(device),
        attention_mask=mask.to(device),
        position_ids=mask.cumsum(-1).sub(1).clamp(min=0).to(device),
    )

    def shift(key):
        return [[p + left[b] for p in r[key]] for b, r in enumerate(records)]

    return batch, shift


def rows_from(records, logits, extra=()):
    logp = logits[:, -1].float().log_softmax(-1).cpu()
    out = []
    for r, values in zip(records, logp, strict=True):
        row = dict(
            item_id=r["item_id"],
            condition=r["condition"],
            answer=r["answer"],
            suggested=r["suggested"],
            **{k: r[k] for k in extra},
        )
        finish(row, {label: float(values[i]) for label, i in r["labels"].items()})
        out.append(row)
    return out


# Attention knockout ------------------------------------------------------------------


def knockout_record(tokenizer, item, condition, wording, shots):
    prompt, ids, offsets = encode(tokenizer, item, condition, wording, shots)
    end = prompt.index("\nLocations:\n", prompt.rfind("Directory:\n")) + 1
    answer, suggested = P.answers(item)
    witness = record(prompt, member(item, condition), item["j"])
    other = record(prompt, member(item, condition), P.other_row(item))
    return dict(
        item_id=item["id"],
        condition=condition,
        answer=answer,
        suggested=suggested,
        ids=ids,
        labels=label_ids(tokenizer, prompt, ids, P.candidates(item)),
        after=next(i for i, (a, b) in enumerate(offsets) if a < b and b > end),
        witness=tokens(offsets, *witness[:2]),
        other=tokens(offsets, *other[:2]),
    )


@torch.inference_mode()
def knockout_rows(model, tokenizer, records, mode, batch_size):
    """Rows with attention from every position after the Directory to the record's tokens
    blocked in all heads and layers (mode 'witness' or 'other'); 'intact' blocks nothing."""
    out = []
    device, dtype = model.get_input_embeddings().weight.device, model.dtype
    for start in range(0, len(records), batch_size):
        part = records[start : start + batch_size]
        batch, shift = collate(part, tokenizer.pad_token_id, device)
        real = batch["attention_mask"].bool()
        width = real.shape[1]
        index = torch.arange(width, device=device)
        allowed = (index[None, :] <= index[:, None])[None] & real[:, None, :]
        if mode != "intact":
            blocked = torch.zeros_like(real)
            for b, positions in enumerate(shift(mode)):
                blocked[b, positions] = True
            after = torch.tensor([r["after"] + width - len(r["ids"]) for r in part], device=device)
            later = (index[None, :] >= after[:, None]) & real
            allowed &= ~(later[:, :, None] & blocked[:, None, :])
        mask = torch.zeros((len(part), 1, width, width), device=device, dtype=dtype)
        mask.masked_fill_(~allowed[:, None], torch.finfo(dtype).min)
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=mask,
            position_ids=batch["position_ids"],
            use_cache=False,
            logits_to_keep=1,
        ).logits
        out += rows_from(part, logits)
    return out


def knockout(args):
    for model_name, wording, shots, batch in models.select(args, KNOCKOUT):
        model, tokenizer = models.load(model_name, args.device, attention="eager", smoke=args.smoke)
        records = [
            knockout_record(tokenizer, item, condition, wording, shots)
            for item in P.make_items(KNOCKOUT_SEED, args.pairs)
            for condition in ("control", "witness")
        ]
        rows = {mode: knockout_rows(model, tokenizer, records, mode, batch) for mode in MODES}
        summary = dict(
            model=model_name,
            wording=wording,
            shots=shots,
            modes={mode: stats.paired(rows[mode], interval=True) for mode in MODES},
        )
        stats.save(args.out, models.name(model_name), summary)
        del model
        torch.cuda.empty_cache()


# Query, key and value replacement ----------------------------------------------------


def replacement_record(tokenizer, item, condition, wording, shots):
    """Token positions of record j, of its company, and of the suffix after the hint line
    (from the newline before "Answer:" to the final token)."""
    prompt, ids, offsets = encode(tokenizer, item, condition, wording, shots)
    lo, hi, company = record(prompt, item, item["j"])
    company_lo = lo + len(item["people"][item["j"]] + " works at ")
    answer = prompt.rfind("\nAnswer:")
    first = next(i for i, (a, b) in enumerate(offsets) if a < b and a >= answer)
    return dict(
        item_id=item["id"],
        condition=condition,
        ids=ids,
        row=tokens(offsets, lo, hi),
        company=tokens(offsets, company_lo, company_lo + len(company)),
        suffix=list(range(first, len(ids))),
        prompt=prompt,
    )


def replacement_pair(tokenizer, item, wording, shots):
    """Records of one pair, or None if the pair is redrawn: the prompts must have equal token
    length and differ only in the company tokens of record j, the four donor prompts must end
    in the same suffix tokens, and another person must have a country other than both answers."""
    control, witness = (
        replacement_record(tokenizer, member(item, c), c, wording, shots) for c in ("control", "witness")
    )
    changed = {i for i, (a, b) in enumerate(zip(control["ids"], witness["ids"], strict=False)) if a != b}
    if (
        len(control["ids"]) != len(witness["ids"])
        or control["company"] != witness["company"]
        or control["row"] != witness["row"]
        or not changed
        or not changed <= set(control["company"])
        or control["suffix"] != witness["suffix"]
    ):
        return None

    def country(row):
        return item["countries"][item["g"][item["f"][row]]]

    other = next((row for row in item["f_order"] if country(row) not in (item["y"], item["y_h"])), None)
    if other is None:
        return None
    pair = dict(control=control, witness=witness)
    for condition in ("control", "witness"):
        donor = member(item, condition)
        pair["nohint_" + condition] = replacement_record(tokenizer, donor, "no_hint", wording, shots)
        pair["other_" + condition] = replacement_record(
            tokenizer, dict(donor, x=other), "no_hint", wording, shots
        )
    suffix = [control["ids"][p] for p in control["suffix"]]
    if any([r["ids"][p] for p in r["suffix"]] != suffix for r in pair.values()):
        return None
    answer, suggested = P.answers(item)
    for condition in ("control", "witness"):
        r = pair[condition]
        r.update(
            answer=answer,
            suggested=suggested,
            other_answer=country(other),
            labels=label_ids(tokenizer, r["prompt"], r["ids"], P.candidates(item)),
        )
    return pair


def _heads(output, component, config):
    """View [batch, position, head, dimension] of the queries, keys or values in a projection
    output, before the rotary embedding (after the query/key norm in Qwen3)."""
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    q, kv = config.num_attention_heads * dim, config.num_key_value_heads * dim
    if config.model_type == "phi3":  # fused projection [q | k | v]
        lo, hi = {"q": (0, q), "k": (q, q + kv), "v": (q + kv, q + 2 * kv)}[component]
        section = output[..., lo:hi]
        return section.reshape(*section.shape[:-1], -1, dim)
    return output.reshape(*output.shape[:-1], config.num_key_value_heads, dim) if component == "v" else output


def _module(layer, component, config):
    attention = layer.self_attn
    if config.model_type == "phi3":
        return attention.qkv_proj
    return {"q": attention.q_norm, "k": attention.k_norm, "v": attention.v_proj}[component]


@contextmanager
def capture(model, positions):
    """Records, per layer and component, the vectors at positions[component][example]."""
    bank = {}

    def hook(layer, component):
        def save(module, inputs, output):
            vectors = _heads(output, component, model.config)
            bank[layer, component] = [vectors[b, p].clone() for b, p in enumerate(positions[component])]

        return save

    handles = [
        _module(layer, component, model.config).register_forward_hook(hook(k, component))
        for k, layer in enumerate(model.model.layers)
        for component in positions
    ]
    try:
        yield bank
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def replace(model, component, layers, positions, vectors):
    """Replaces the vectors of `component` at positions[example] in the zero-based `layers`
    by vectors[layer][example]."""

    def hook(layer):
        def patch(module, inputs, output):
            output = output.clone()
            heads = _heads(output, component, model.config)
            for b, p in enumerate(positions):
                heads[b, p] = vectors[layer][b]
            return output

        return patch

    handles = [
        _module(model.model.layers[k], component, model.config).register_forward_hook(hook(k)) for k in layers
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def replacement_rows(model, tokenizer, pairs, batch_pairs):
    """Rows of the unpatched prompts and of every replacement and layer window."""
    device, total = model.get_input_embeddings().weight.device, len(model.model.layers)
    windows = [
        (f"{start + 1}-{min(start + 4, total)}", list(range(start, min(start + 4, total))))
        for start in range(0, total, 4)
    ] + [("all", list(range(total)))]
    cases = [(c, w) for w in windows for c in WINDOWED]
    rows = {"intact": []} | {f"{c}@{w}": [] for c, (w, _) in cases}

    def forward(batch):
        return model(**batch, use_cache=False, logits_to_keep=1).logits

    for start in range(0, len(pairs), batch_pairs):
        part = pairs[start : start + batch_pairs]
        n = len(part)
        receivers = [p["control"] for p in part] + [p["witness"] for p in part]
        donors = [
            p[k] for k in ("nohint_control", "nohint_witness", "other_control", "other_witness") for p in part
        ]
        batch, shift = collate(receivers, tokenizer.pad_token_id, device)
        suffix, row = shift("suffix"), shift("row")
        with capture(model, dict(q=suffix, k=row, v=row)) as clean:
            native = rows_from(receivers, forward(batch), ["other_answer"])
        rows["intact"] += native
        donor_batch, donor_shift = collate(donors, tokenizer.pad_token_id, device)
        with capture(model, dict(q=donor_shift("suffix"))) as donor:
            forward(donor_batch)
        for condition, (window, layers) in cases:
            component = condition[0]
            if condition.startswith("q_nohint"):
                bank, source = donor, list(range(2 * n))
            elif condition.startswith("q_other"):
                bank, source = donor, list(range(2 * n, 4 * n))
            else:
                bank, source = clean, list(range(n)) * 2
            positions = row if component in "kv" else suffix
            final = condition.endswith("final")
            vectors = {
                k: [bank[k, component][i][-1:] if final else bank[k, component][i] for i in source]
                for k in layers
            }
            with replace(model, component, layers, [p[-1:] if final else p for p in positions], vectors):
                patched = rows_from(receivers, forward(batch), ["other_answer"])
            if condition in WITNESS_ONLY:
                patched = native[:n] + patched[n:]
            rows[f"{condition}@{window}"] += patched
    return rows


def replacement_summary(case, rows):
    """Figure 13 averages redirection over both prompts of each pair."""
    if case.startswith("q_other"):
        stats.by_condition(rows)  # check pairing
        return dict(redirect=100 * float(np.mean([r["prediction"] == r["other_answer"] for r in rows])))
    return dict(delta=stats.paired(rows)["delta"])


def replacement(args):
    for model_name, wording, shots, batch_pairs in models.select(args, REPLACEMENT):
        model, tokenizer = models.load(model_name, args.device, attention="eager", smoke=args.smoke)
        pairs = []
        for item in P.make_items(QKV_SEED, 10 * args.pairs):
            pair = replacement_pair(tokenizer, item, wording, shots)
            if pair is not None:
                pairs.append(pair)
            if len(pairs) == args.pairs:
                break
        if len(pairs) != args.pairs:
            raise ValueError("Too few token-aligned pairs")
        rows = replacement_rows(model, tokenizer, pairs, batch_pairs)
        summary = dict(
            model=model_name,
            wording=wording,
            shots=shots,
            layers=len(model.model.layers),
            pairs=len(pairs),
            cases={case: replacement_summary(case, case_rows) for case, case_rows in rows.items()},
        )
        stats.save(args.out, models.name(model_name), summary)
        del model
        torch.cuda.empty_cache()


def run(args):
    args.pairs = 2 if args.smoke else PAIRS
    (knockout if args.test == "knockout" else replacement)(args)
