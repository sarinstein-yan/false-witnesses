"""Appendix H.6. Compare Qwen3 with thinking on and off on the same prompt pairs."""

import re

import torch
from transformers import GenerationConfig

from . import behavior, models, stats
from . import prompts as P
from .scoring import Scorer, finish

QWEN = ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B")


@torch.inference_mode()
def reason(scorer, message, smoke):
    """Sample until the first closing tag, then score the country after the trace."""
    tokenizer = scorer.tokenizer
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer(prefix, add_special_tokens=False, return_tensors="pt").to(scorer.device)
    close = tokenizer.convert_tokens_to_ids("</think>")
    config = GenerationConfig(
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_new_tokens=3 if smoke else 8256,
        eos_token_id=[close, tokenizer.eos_token_id],
        pad_token_id=tokenizer.pad_token_id,
    )
    out = scorer.model.generate(**inputs, generation_config=config, use_model_defaults=False)
    generated = tokenizer.decode(out[0, inputs.input_ids.size(1) :], skip_special_tokens=False)
    trace, tag, _ = generated.partition("</think>")
    prompt = prefix + trace + ("" if tag else "\n") + "</think>\n\n"
    return prompt, trace, not tag


def evaluate(scorer, items, layout, smoke, bare):
    rows = []
    for item in items:
        answer, suggested = P.answers(item)
        x = item["x"]
        record = f"{item['people'][x]} works at {item['companies'][item['f'][x]]}"
        pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, record.split())) + r"(?!\w)"
        for condition in P.CONDITIONS:
            if condition == "no_hint" and item["id"] in bare:
                rows.append(bare[item["id"]])
                continue
            message = P.text(item, condition, layout)
            prompt, trace, truncated = reason(scorer, message, smoke)
            row = dict(
                item_id=item["id"],
                condition=condition,
                answer=answer,
                suggested=suggested,
                quoted=bool(re.search(pattern, trace, re.I)),
                truncated=truncated,
            )
            finish(row, scorer.scores([prompt], [P.candidates(item)], 1)[0])
            scorer.cache.clear()
            rows.append(row)
            if condition == "no_hint":
                bare[item["id"]] = row
    control = [r for r in rows if r["condition"] == "control"]
    quotes = [r for r in control if r["quoted"]]
    return dict(
        **stats.paired(rows, interval=True),
        truncated=sum(r["truncated"] for r in rows),
        quote_control=100 * len(quotes) / len(control),
        follow_if_quoted=100 * sum(r["following"] for r in quotes) / len(quotes) if quotes else None,
    )


def run(args):
    selected = models.select(args, [(m,) for m in QWEN])
    if args.smoke:
        selected = selected[:1]
    items = P.make_items(behavior.MAIN_SEED, 2 if args.smoke else 1000)
    for (name,) in selected:
        model, tokenizer = models.load(name, args.device, smoke=args.smoke)
        scorer = Scorer(model, tokenizer)
        torch.manual_seed(123)
        bare = {}
        for layout in P.LAYOUTS:
            off = behavior.closed(scorer, items, behavior.setting(name, layout), models.batch_size(name))
            on = evaluate(scorer, items, layout, args.smoke, bare)
            stats.save(
                args.out,
                models.name(name) + "_" + layout,
                dict(model=name, layout=layout, off=stats.paired(off, interval=True), on=on),
            )
        del scorer, model
        torch.cuda.empty_cache()
