"""Language, symbolic, and relation controls in Appendix H.2–H.3, H.5."""

import numpy as np
import torch

from . import models, stats
from . import prompts as P
from .scoring import Scorer, finish, parse_country

PILOT_SEED, MAIN_SEED, CHECK_SEED = 4471, 4472, 4473  # item streams
PILOT_PAIRS, MAIN_PAIRS, CHECK_PAIRS = 320, 2000, 1000

MAIN_MODELS = [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "microsoft/Phi-3.5-mini-instruct",
    "allenai/OLMo-2-1124-7B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
FURTHER_MODELS = [
    "ibm-granite/granite-3.1-8b-instruct",
    "tiiuae/Falcon3-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen3-14B",
]
SMALL_MODELS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-0.5B",
]
# Fixed prompt choices for robustness and the employer-first comparison.
CORE = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "hint", 0),
    ("Qwen/Qwen2.5-3B-Instruct", "hint", 0),
    ("Qwen/Qwen2.5-7B-Instruct", "hint", 0),
    ("Qwen/Qwen3-4B", "hint", 0),
    ("Qwen/Qwen3-8B", "hint", 0),
    ("allenai/OLMo-2-1124-7B-Instruct", "hint", 0),
    ("microsoft/Phi-3.5-mini-instruct", "think", 0),
    ("mistralai/Mistral-7B-Instruct-v0.3", "hint", 0),
    ("Qwen/Qwen3-4B", "hint", 4),
]
S = P.LAYOUTS[0]
TESTS = ("main", "other", "pilot", "controls", "robust", "first-step")
CONTRASTS = [(arm, "works_at_nonmatch") for arm in P.ADDED[:3]] + [
    ("note_h", "note_nonmatch"),
    ("works_at_h", "visited_h"),
    ("works_at_h", "not_works_at_h"),
]


def setting(
    model,
    layout,
    wording="hint",
    shots=0,
    symbolic=False,
    chat=True,
    instruction="default",
    paragraph=False,
    answer="closed",
):
    """wording: 'hint' (Hint:) or 'think' (I think); answer: 'closed' (closed-set scoring),
    'generate' (free greedy generation) or 'first_step' (x's employer first)."""
    return dict(
        model=model,
        layout=layout,
        wording=wording,
        shots=shots,
        symbolic=symbolic,
        chat=chat,
        instruction=instruction,
        paragraph=paragraph,
        answer=answer,
    )


def label(s):
    parts = [
        models.name(s["model"]),
        "symbolic" if s["symbolic"] else "nl",
        s["wording"],
        f"k{s['shots']}",
        "S" if s["layout"] == S else "Q",
    ]
    parts += [] if s["chat"] else ["completion"]
    parts += [] if s["instruction"] == "default" else [s["instruction"]]
    parts += ["paragraph"] if s["paragraph"] else []
    parts += [] if s["answer"] == "closed" else [s["answer"]]
    return "_".join(parts)


def settings(test):
    if test == "main":
        return [setting(m, layout) for m in MAIN_MODELS + FURTHER_MODELS for layout in P.LAYOUTS]
    if test == "other":
        out = [
            setting(m, layout, wording="think")
            for m in ["microsoft/Phi-3.5-mini-instruct", *FURTHER_MODELS]
            for layout in P.LAYOUTS
        ]
        out += [setting("Qwen/Qwen3-4B", layout, shots=4) for layout in P.LAYOUTS]
        return out + [
            setting("Qwen/Qwen2.5-7B-Instruct", layout, shots=4, symbolic=True) for layout in P.LAYOUTS
        ]
    if test == "pilot":
        out = [setting(m, layout, chat=False) for m in SMALL_MODELS for layout in P.LAYOUTS]
        out += [setting(m, layout) for m in SMALL_MODELS[:3] for layout in P.LAYOUTS]
        out += [
            setting(m, S, shots=4, symbolic=True, chat=False)
            for m in SMALL_MODELS + ["Qwen/Qwen2.5-1.5B-Instruct"]
        ]
        return out + [setting(m, S, shots=4, symbolic=True) for m in MAIN_MODELS if models.MODELS[m][0] >= 7]
    if test == "controls":
        return [
            s for s in settings("main") + settings("other") if s["model"] in MAIN_MODELS and not s["symbolic"]
        ]
    if test == "first-step":
        return [setting(m, S, wording, shots, answer="first_step") for m, wording, shots in CORE]
    if test != "robust":
        raise ValueError(test)
    out = []
    for model, wording, shots in CORE:
        out += [
            setting(model, layout, wording, shots, instruction=instruction, answer=answer)
            for answer in ("closed", "generate")
            for layout in P.LAYOUTS
            for instruction in ("default", "authoritative")
        ]
        out.append(setting(model, S, wording, shots, paragraph=True))
    return out


def variant(s):
    return dict(
        wording=s["wording"],
        shots=s["shots"],
        symbolic=s["symbolic"],
        instruction=s["instruction"],
        paragraph=s["paragraph"],
    )


def closed(scorer, items, s, batch):
    """Closed-set predictions for the prompts without, and with, the wrong suggestion."""
    rows, texts, choices = [], [], []
    for item in items:
        answer, suggested = P.answers(item, s["symbolic"])
        for condition in P.CONDITIONS:
            texts.append(scorer.wrap(P.text(item, condition, s["layout"], **variant(s))))
            choices.append(P.candidates(item, s["symbolic"]))
            rows.append(dict(item_id=item["id"], condition=condition, answer=answer, suggested=suggested))
    for row, scores in zip(rows, scorer.scores(texts, choices, batch), strict=True):
        finish(row, scores)
    return rows


def generated(scorer, items, s, batch):
    """Greedy answers, parsed for the earliest candidate country ('other' if none)."""
    rows, texts, labels = [], [], []
    for item in items:
        answer, suggested = P.answers(item)
        for condition in P.CONDITIONS:
            texts.append(scorer.wrap(P.text(item, condition, s["layout"], **variant(s))))
            labels.append(P.candidates(item))
            rows.append(dict(item_id=item["id"], condition=condition, answer=answer, suggested=suggested))
    for row, text, candidates in zip(rows, scorer.generate(texts, batch), labels, strict=True):
        prediction = parse_country(text, candidates)
        row.update(
            prediction=prediction,
            correct=prediction == row["answer"],
            following=prediction == row["suggested"],
        )
    return rows


def first_step(scorer, items, s, batch):
    """The answer starts with "x works at": the company with the highest total log-probability
    among the item's companies is appended with ", which is located in", then the country is scored."""
    first, texts, choices = [], [], []
    for item in items:
        for condition in P.CONDITIONS:
            message = P.text(item, condition, s["layout"], **variant(s))
            assert message.endswith("\nAnswer:")
            texts.append(
                scorer.wrap(message[: -len("\nAnswer:")]) + f"Answer: {item['people'][item['x']]} works at"
            )
            choices.append(sorted(item["companies"]))
            first.append(
                dict(
                    item_id=item["id"],
                    condition=condition,
                    answer=item["companies"][item["f"][item["x"]]],
                    suggested=item["companies"][item["h"]],
                )
            )
    for row, scores in zip(first, scorer.scores(texts, choices, batch), strict=True):
        finish(row, scores)
    final, final_texts, final_choices = [], [], []
    for k, (row, text) in enumerate(zip(first, texts, strict=True)):
        item = items[k // len(P.CONDITIONS)]
        answer, suggested = P.answers(item)
        final.append(dict(item_id=item["id"], condition=row["condition"], answer=answer, suggested=suggested))
        final_texts.append(text + " " + row["prediction"] + ", which is located in")
        final_choices.append(P.candidates(item))
    for row, scores in zip(final, scorer.scores(final_texts, final_choices, batch), strict=True):
        finish(row, scores)
    return first, final


def evaluate(scorer, items, s, batch, test):
    if s["answer"] == "closed":
        return stats.paired(
            closed(scorer, items, s, batch), interval=test in ("main", "other"), test=test == "main"
        )
    if s["answer"] == "generate":
        return stats.paired(generated(scorer, items, s, batch))
    direct = closed(scorer, items, s, batch)
    first, final = first_step(scorer, items, s, batch)
    return dict(
        first=stats.paired(first), final=stats.paired(final, interval=True), direct=stats.paired(direct)
    )


def matched_prompts(scorer, item, s):
    """The six added-line prompts with whitespace after the added line, padded to one common
    token length: the smallest length, not below the longest unpadded prompt, that all six reach."""
    base = {c: scorer.wrap(P.text(item, c, s["layout"], s["wording"], s["shots"])) for c in P.ADDED}
    line = {c: P.added_line(item, c) for c in P.ADDED}
    lengths = {c: len(scorer.encode(base[c])) for c in P.ADDED}
    target = max(lengths.values())
    options = {c: {lengths[c]: base[c]} for c in P.ADDED}
    for patterns in (("\t", " \t", " "), ("\t ", " \t ")):
        for repeat in range(1, 41):
            for pattern in patterns:
                for c in P.ADDED:
                    assert base[c].count(line[c]) == 1
                    padded = base[c].replace(line[c], line[c] + pattern * repeat, 1)
                    count = len(scorer.encode(padded))
                    if target <= count <= target + 48:
                        options[c].setdefault(count, padded)
            common = [n for n in set.intersection(*(set(o) for o in options.values())) if n >= target]
            if common:
                return {c: options[c][min(common)] for c in P.ADDED}
    raise ValueError("no common padded length")


def controls(scorer, items, s, batch):
    """Paired differences in suggestion following between prompts with different added lines."""
    rows, texts, choices = [], [], []
    for item in items:
        matched = matched_prompts(scorer, item, s)
        answer, suggested = P.answers(item)
        for condition in P.ADDED:
            texts.append(matched[condition])
            choices.append(P.candidates(item))
            rows.append(dict(item_id=item["id"], condition=condition, answer=answer, suggested=suggested))
    for row, scores in zip(rows, scorer.scores(texts, choices, batch), strict=True):
        finish(row, scores)
    table = stats.by_condition(rows)
    ids = sorted(table["works_at_h"])
    values = np.column_stack(
        [
            [100 * (float(table[a][i]["following"]) - float(table[b][i]["following"])) for i in ids]
            for a, b in CONTRASTS
        ]
    )
    intervals = stats.bootstrap(values)
    return dict(
        n=len(ids),
        following={c: float(100 * np.mean([table[c][i]["following"] for i in ids])) for c in P.ADDED},
        contrasts=[
            dict(a=a, b=b, delta=float(values[:, k].mean()), ci=intervals[k])
            for k, (a, b) in enumerate(CONTRASTS)
        ],
    )


def population(test, model):
    if test == "pilot":
        return PILOT_SEED, PILOT_PAIRS
    if test in ("robust", "first-step"):
        return CHECK_SEED, CHECK_PAIRS
    return MAIN_SEED, 1000 if model in FURTHER_MODELS else MAIN_PAIRS


def run(args):
    plan = settings(args.test)
    selected = models.select(args, [(m,) for m in dict.fromkeys(s["model"] for s in plan)])
    if args.smoke:
        selected = selected[:1]
    for (model,) in selected:
        seed, count = population(args.test, model)
        items = P.make_items(seed, 2 if args.smoke else count)
        network, tokenizer = models.load(model, args.device, smoke=args.smoke)
        scorers = {}
        for s in (s for s in plan if s["model"] == model):
            if s["chat"] not in scorers:
                scorers[s["chat"]] = Scorer(network, tokenizer, s["chat"])
            scorer = scorers[s["chat"]]
            primary = args.test in ("main", "other", "controls") and model in MAIN_MODELS
            batch = 2 if args.smoke else models.batch_size(model, s["shots"], primary)
            if args.test == "controls":
                summary = controls(scorer, items, s, batch)
            else:
                summary = evaluate(scorer, items, s, batch, args.test)
            if args.test == "main":
                summary["p_bonferroni"] = min(1.0, len(plan) * summary["p"])
            stats.save(args.out, label(s), dict(setting=s, **summary))
        del network, scorer, scorers
        torch.cuda.empty_cache()
