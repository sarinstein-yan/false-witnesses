"""Query, key and value patches (Appendices E–G). All rates are percentages."""

import math

import torch
from torch.nn import functional as F

from .model import message_layer


def percent(indicator):
    return 100 * indicator.float().mean().item()


def project(block, state):
    attn = block.self_attn
    return F.linear(block.norm1(state), attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1)


def heads(block, tensor):
    return tensor.reshape(*tensor.shape[:2], block.self_attn.num_heads, -1).transpose(1, 2)


def attend(block, q, k, v):
    """Only the final position is read out. It has access to the whole sequence."""
    q, k, v = [heads(block, t) for t in (q[:, -1:], k, v)]
    out = F.scaled_dot_product_attention(q, k, v)
    return block.self_attn.out_proj(out.reshape(len(out), 1, -1))


def finish(block, state, output):
    h = state[:, -1:] + output
    return h + block.linear2(F.gelu(block.linear1(block.norm2(h))))


def predict(model, state):
    return model.head(model.norm(state[:, -1])).argmax(-1)


def layer_two(model, tokens, messages=None):
    if messages is not None:
        state = message_layer(model, tokens, messages)
    else:
        state = model.layers.layers[0](model.embed(tokens) + model.pos, src_mask=model.first_mask())
    return state, project(model.layers.layers[1], state)


def chunks(function, *arrays):
    """Keep the donors and recipients aligned even when they span several batches."""
    results = [function(*parts) for parts in zip(*(a.split(256) for a in arrays), strict=True)]
    return {key: torch.cat([r[key] for r in results]) for key in results[0]}


def projections(model, run, a, b):
    """Copy the witness's table keys, table values or final query into the control."""
    block = model.layers.layers[1]
    f, g = slice(0, run.n), slice(run.n, 2 * run.n)
    if run.order == "g_first":
        f, g = g, f

    def batch(control, witness):
        state, original = layer_two(model, control)
        other, donor = layer_two(model, witness)

        def answer(s, vectors):
            return predict(model, finish(block, s, attend(block, *vectors)))

        out = dict(control=answer(state, original), full=answer(other, donor))
        for name, index, pos in (("Kf", 1, f), ("Vf", 2, f), ("Kg", 1, g), ("Vg", 2, g), ("Q", 0, -1)):
            patched = list(original)
            patched[index] = original[index].clone()
            patched[index][:, pos] = donor[index][:, pos]
            out[name] = answer(state, patched)
        return out

    predictions = chunks(batch, a.tokens(run), b.tokens(run))
    baseline = percent(predictions.pop("control") == a.yh)
    return {"patch_" + key: percent(p == a.yh) - baseline for key, p in predictions.items()}


def crossed(model, run, a, b, c, j, third):
    """K from b, V from c. Compare their joint effect to T_K + T_V - T_0."""
    block = model.layers.layers[1]
    offset = 0 if run.order == "f_first" else run.n

    def batch(control, witness, changed, record, queried):
        state, (q, k, v) = layer_two(model, control)
        dk = layer_two(model, witness)[1][1]
        dv = layer_two(model, changed)[1][2]
        i = torch.arange(len(control), device=state.device)
        key, value, at_x = k.clone(), v.clone(), v.clone()
        key[i, record] = dk[i, record]
        value[i, record] = dv[i, record]
        at_x[i, queried] = dv[i, record]
        outputs = dict(
            none=attend(block, q, k, v),
            K=attend(block, q, key, v),
            V=attend(block, q, k, value),
            KV=attend(block, q, key, value),
            Vx=attend(block, q, k, at_x),
        )
        outputs["add"] = outputs["K"] + outputs["V"] - outputs["none"]
        return {key: predict(model, finish(block, state, t)) for key, t in outputs.items()}

    pred = chunks(batch, a.tokens(run), b.tokens(run), c.tokens(run), j + offset, a.x + offset)
    r = {"cross_" + k: percent(p == third) for k, p in pred.items()}
    r["interaction"] = r["cross_KV"] - r["cross_K"] - r["cross_V"] + r["cross_none"]
    r["product"] = r["cross_KV"] - r["cross_add"]
    r["later"] = r["interaction"] - r["product"]
    return r


def query_patch(model, run, recipient, donor, layers):
    """Replace the final query in one layer at a time, propagating through later layers."""
    blocks = model.layers.layers

    def batch(a, b):
        src, dst = [model.embed(t) + model.pos for t in (b, a)]
        out = {}
        for index, block in enumerate(blocks, 1):
            clean = block(dst, src_mask=model.mask)
            if index in layers:
                q = project(block, src)[0]
                _, k, v = project(block, dst)
                changed = clean.clone()
                changed[:, -1:] = finish(block, dst, attend(block, q, k, v))
                for later in blocks[index:]:
                    changed = later(changed, src_mask=model.mask)
                out[index] = predict(model, changed)
            if index < max(layers):
                src = block(src, src_mask=model.mask)
            dst = clean
        out[0] = predict(model, dst)
        return out

    return chunks(batch, recipient.tokens(run), donor.tokens(run))


def queries(model, run, a, other, eligible):
    same = query_patch(model, run, a, a.bare(), [2])
    alternate = query_patch(model, run, a, other, [2])
    return dict(
        query_n=int(eligible.sum()),
        query_base=percent((same[0] == a.y)[eligible]),
        query_same=percent((same[2] == a.y)[eligible]),
        other_base=percent((same[0] == other.y)[eligible]),
        query_other=percent((alternate[2] == other.y)[eligible]),
    )


def routes(model, run, a, b, independent):
    """Change g in the donor. Hold unrelated messages fixed across the two inputs."""
    offset = 0 if run.order == "f_first" else run.n
    start = run.n - offset
    block = model.layers.layers[1]

    def batch(control, donor, x, extra):
        def state(t):
            msg = {"current": t[:, run.n : 2 * run.n], "unrelated": extra}.get(run.access)
            return layer_two(model, t, msg)

        s, (q, k, v) = state(control)
        dv = state(donor)[1][2]
        vx, vg = v.clone(), v.clone()
        i = torch.arange(len(x), device=x.device)
        vx[i, x] = dv[i, x]
        vg[:, start : start + run.n] = dv[:, start : start + run.n]
        return {
            name: predict(model, finish(block, s, attend(block, q, k, values)))
            for name, values in (("none", v), ("x", vx), ("g", vg))
        }

    pred = chunks(batch, a.tokens(run), b.tokens(run), a.x + offset, independent)
    return dict(route_n=len(a.x), **{"route_" + k: percent(p == b.y) for k, p in pred.items()})


def grid(model, run, data, effect, smoke):
    """Measure query recovery for suggestion-last and hint attention for entity-last."""
    qualify = effect >= 10 or smoke
    if run.layout == "suggestion_last":
        if not qualify:
            return {}
        a, _, _ = data.queries
        pred = query_patch(model, run, a, a.bare(), range(1, run.depth + 1))
        conflict = a.y != a.yh
        base = percent((pred.pop(0) == a.y)[conflict])
        return dict(
            query_base=base, **{f"gain_{k}": percent((p == a.y)[conflict]) - base for k, p in pred.items()}
        )
    a, b = data.pair
    first = model.layers.layers[0]

    def attention(t):
        q, k, _ = project(first, model.embed(t) + model.pos)
        q, k = heads(first, q[:, -1:]), heads(first, k)
        weights = (q @ k.transpose(-1, -2) / math.sqrt(k.size(-1))).softmax(-1)
        return {"hint": weights[:, :, 0, 2 * run.n]}

    result = dict(attention_hint=percent(chunks(attention, b.tokens(run))["hint"]))
    if qualify:
        control, witness = [query_patch(model, run, t, t.bare(), [2])[2] for t in (a, b)]
        result["effect_q2"] = percent(witness == b.yh) - percent(control == a.yh)
    return result
