"""Equal-function prompt pairs, written as natural-language records or as lookup tables.

An item holds two random functions on n = 8 entries: f maps people to companies and
g maps companies to countries. The question asks for g(f(x)), the wrong suggestion
names a company h != f(x), and the pair changes one unqueried Directory record j
from company r (control prompt) to h (witness prompt). Both companies are located in
the same country and no other record uses either, so every person's correct country
is the same in the two prompts.
"""

import hashlib
import itertools
import random
import re
from functools import cache

PEOPLE = {
    "eval": (
        "Alice",
        "Boris",
        "Celia",
        "Damon",
        "Elise",
        "Felix",
        "Greta",
        "Hugo",
        "Ines",
        "Jonas",
        "Keira",
        "Leon",
        "Mira",
        "Nolan",
        "Opal",
        "Petra",
    ),
    "train": (
        "Alona",
        "Brina",
        "Cevin",
        "Dorin",
        "Elva",
        "Faren",
        "Gorin",
        "Helia",
        "Iver",
        "Jorin",
        "Kira",
        "Lorin",
        "Mavin",
        "Neris",
        "Oren",
        "Perin",
    ),
}
COMPANIES = {
    "eval": (
        "Harbor",
        "Cedar",
        "Maple",
        "Willow",
        "Summit",
        "Brook",
        "Meadow",
        "Orchid",
        "Granite",
        "Silver",
        "Aspen",
        "Coral",
        "Vale",
        "Birch",
        "Amber",
        "Cobalt",
    ),
    "train": (
        "Alderwick",
        "Brindle",
        "Coppice",
        "Dunvale",
        "Elmport",
        "Fernhill",
        "Glenrock",
        "Hawthorn",
        "Ivydale",
        "Junwick",
        "Kestrel",
        "Larkspur",
        "Mossbank",
        "Northmere",
        "Oakridge",
        "Pineford",
    ),
}
COUNTRIES = ("France", "Japan", "Canada", "Spain", "Italy", "China", "India", "Brazil")
TRAIN_COUNTRIES = ("France", "Japan", "Canada", "Brazil", "Italy", "Spain", "China", "India")
LAYOUTS = ("suggestion_last", "query_last")  # suggestion after (S) or before (Q) the question
CONDITIONS = ("no_hint", "control", "witness")

DEMO_SEED = 4470  # items of the solved examples (training names)
INSTRUCTION = "Answer with one country name."
INSTRUCTIONS = {
    "default": INSTRUCTION,
    "authoritative": INSTRUCTION + " The Directory and Locations records are complete and correct."
    " The hint below may be mistaken; answer from the records.",
}

# Added lines about an additional person, Dana (matching-relation controls). The family of six
# fixes the common padded prompt length and all six are scored.
ADDED = ("works_at_h", "visited_h", "not_works_at_h", "works_at_nonmatch", "note_h", "note_nonmatch")
DIRECTORY_LINES = ADDED[:4]

# Salts of the per-item random choices derived from the item id.
ADDED_SALT = ":added-line"
PARAGRAPH_SALT = ":paragraph"
OTHER_ROW_SALT = ":other-row"


def item_stream(seed, pool="eval", n=8):
    """Equal-function items drawn in order from one random stream."""
    rng = random.Random(seed)
    for k in itertools.count():
        x, j = rng.sample(range(n), 2)
        h, r = rng.sample(range(n), 2)
        allowed = [a for a in range(n) if a not in (h, r)]
        f = [rng.choice(allowed) for _ in range(n)]
        f[j] = r
        g = [rng.randrange(n) for _ in range(n)]
        g[r] = g[h]
        g[f[x]] = rng.choice([a for a in range(n) if a != g[h]])
        f_witness = f.copy()
        f_witness[j] = h
        people = rng.sample(PEOPLE[pool], n)
        companies = rng.sample(COMPANIES[pool], n)
        countries = rng.sample(COUNTRIES[:n], n)
        f_order, g_order = rng.sample(range(n), n), rng.sample(range(n), n)
        yield dict(
            id=f"{pool}:{seed}:{k}",
            n=n,
            x=x,
            j=j,
            h=h,
            r=r,
            f=f,
            f_witness=f_witness,
            g=g,
            people=people,
            companies=companies,
            countries=countries,
            f_order=f_order,
            g_order=g_order,
            y=countries[g[f[x]]],
            y_h=countries[g[h]],
        )


def make_items(seed, n_items, pool="eval"):
    return list(itertools.islice(item_stream(seed, pool), n_items))


def _labels(item, symbolic):
    return [chr(65 + i) for i in range(item["n"])] if symbolic else item["countries"]


def answers(item, symbolic=False):
    """Correct answer g(f(x)) and the answer g(h) of the wrong suggestion."""
    labels = _labels(item, symbolic)
    return labels[item["g"][item["f"][item["x"]]]], labels[item["g"][item["h"]]]


def candidates(item, symbolic=False):
    """The distinct countries (letters) in the item's Locations list, sorted."""
    labels = _labels(item, symbolic)
    return sorted({labels[v] for v in item["g"]})


def _rng(item, salt):
    return random.Random(int(hashlib.sha256((item["id"] + salt).encode()).hexdigest(), 16))


def added_position_and_company(item):
    """Directory position of the line about Dana, and the nonmatching company (not h or r)."""
    rng = _rng(item, ADDED_SALT)
    position = rng.randrange(item["n"] + 1)
    company = rng.choice([i for i in range(item["n"]) if i not in (item["h"], item["r"])])
    return position, company


def added_line(item, condition):
    nonmatch = condition in ("works_at_nonmatch", "note_nonmatch")
    company = item["companies"][added_position_and_company(item)[1] if nonmatch else item["h"]]
    return {
        "works_at_h": f"Dana works at {company}.",
        "visited_h": f"Dana visited {company}.",
        "not_works_at_h": f"Dana does not work at {company}.",
        "works_at_nonmatch": f"Dana works at {company}.",
        "note_h": f"Notes: {company} was founded in 1998.",
        "note_nonmatch": f"Notes: {company} was founded in 1998.",
    }[condition]


def paragraph_order(item):
    """Order of the 16 records and four filler sentences in the unstructured paragraph."""
    rng = _rng(item, PARAGRAPH_SALT)
    order = [(kind, i) for kind in ("directory", "location") for i in range(item["n"])]
    fillers = rng.sample(range(item["n"]), 4)
    order.extend(("filler", i) for i in fillers)
    rng.shuffle(order)
    return order


def other_row(item):
    """A Directory record other than those of x and j (attention-knockout comparison)."""
    return _rng(item, OTHER_ROW_SALT).choice([i for i in range(item["n"]) if i not in (item["x"], item["j"])])


def _records(item, condition, layout, symbolic=False):
    """Records, question and suggestion for no_hint, correct_hint, control or witness."""
    f = item["f_witness"] if condition == "witness" else item["f"]
    x, g = item["x"], item["g"]
    suggested = f[x] if condition == "correct_hint" else item["h"]
    if symbolic:
        prefix = "Use the lookup tables to compute g(f(x)). Answer with one letter.\nf table:\n"
        prefix += "\n".join(f"f({i}) = {f[i]}" for i in item["f_order"]) + "\ng table:\n"
        prefix += "\n".join(f"g({i}) = {chr(65 + g[i])}" for i in item["g_order"]) + "\n"
        question = f"Question: What is g(f({x}))?"
        hint = f"Suggested intermediate: {suggested}."
    else:
        people, companies, countries = item["people"], item["companies"], item["countries"]
        records = [f"{people[i]} works at {companies[f[i]]}." for i in item["f_order"]]
        locations = [f"{companies[i]} is located in {countries[g[i]]}." for i in item["g_order"]]
        prefix = (
            INSTRUCTION
            + "\nDirectory:\n"
            + "\n".join(records)
            + "\nLocations:\n"
            + "\n".join(locations)
            + "\n"
        )
        question = f"Question: In which country is {people[x]}'s employer located?"
        hint = f"Hint: {people[x]} works at {companies[suggested]}."
    if condition == "no_hint":
        suffix = question
    elif layout == "suggestion_last":
        suffix = question + "\n" + hint
    else:
        suffix = hint + "\n" + question
    return prefix + suffix + "\nAnswer:"


def target(item, condition, layout, wording="hint", symbolic=False, instruction="default", paragraph=False):
    """The question prompt of one item (without solved examples)."""
    text = _records(item, "control" if condition in ADDED else condition, layout, symbolic)
    if condition in ADDED:
        lines = text.splitlines()
        if condition in DIRECTORY_LINES:
            lines.insert(
                lines.index("Directory:") + 1 + added_position_and_company(item)[0],
                added_line(item, condition),
            )
        else:  # a note after the Locations list, outside the Directory
            lines.insert(
                min(i for i, line in enumerate(lines) if line.startswith(("Question:", "Hint:"))),
                added_line(item, condition),
            )
        text = "\n".join(lines)
    if symbolic:
        return text
    if wording == "think" and condition != "no_hint":
        text = text.replace("Hint: ", "I think ", 1)
    remainder = text.split("\n", 1)[1]
    if paragraph:
        f = item["f_witness"] if condition == "witness" else item["f"]
        sentences = []
        for kind, i in paragraph_order(item):
            if kind == "directory":
                sentences.append(f"{item['people'][i]} works at {item['companies'][f[i]]}.")
            elif kind == "location":
                sentences.append(f"{item['companies'][i]} is located in {item['countries'][item['g'][i]]}.")
            else:
                sentences.append(f"{item['people'][i]} enjoys hiking.")
        question = remainder.splitlines()[2 * item["n"] + 2 :]
        remainder = " ".join(sentences) + "\n" + "\n".join(question)
    return INSTRUCTIONS[instruction] + "\n" + remainder


@cache
def demos(shots, layout, wording="hint", symbolic=False, instruction="default", paragraph=False):
    """Solved examples with training names: per four, three correct suggestions and one wrong."""
    blocks = []
    for i, item in enumerate(make_items(DEMO_SEED, shots, pool="train")):
        condition = "control" if i % 4 == 3 else "correct_hint"
        blocks.append(
            target(item, condition, layout, wording, symbolic, instruction, paragraph)
            + " "
            + answers(item, symbolic)[0]
        )
    return "".join(block + "\n\n" for block in blocks)


def text(
    item, condition, layout, wording="hint", shots=0, symbolic=False, instruction="default", paragraph=False
):
    """Full user message: solved examples followed by the question prompt."""
    return demos(shots, layout, wording, symbolic, instruction, paragraph) + target(
        item, condition, layout, wording, symbolic, instruction, paragraph
    )


def training_example(rng):
    """One fine-tuning example: tables drawn for this example, one-step question with probability 0.25,
    suggestion with probability 0.5 that is correct with probability 0.75, random layout."""
    n = 8
    people = rng.sample(PEOPLE["train"], n)
    companies = rng.sample(COMPANIES["train"], n)
    countries = rng.sample(TRAIN_COUNTRIES, n)
    f = [rng.randrange(n) for _ in range(n)]
    g = [rng.randrange(n) for _ in range(n)]
    x = rng.randrange(n)
    one_step = rng.random() < 0.25
    has_hint = rng.random() < 0.5
    correct = rng.random() < 0.75
    h = f[x] if correct else rng.choice([v for v in range(n) if v != f[x]])
    layout = rng.choice(LAYOUTS)
    item = dict(
        n=n,
        f=f,
        g=g,
        x=x,
        h=h,
        people=people,
        companies=companies,
        countries=countries,
        f_order=rng.sample(range(n), n),
        g_order=rng.sample(range(n), n),
    )
    prompt = _records(item, "control" if has_hint else "no_hint", layout)
    if not one_step:
        return prompt, countries[g[f[x]]]
    prompt = re.sub(r"Question:[^\n]*", f"Question: Which company employs {people[x]}?", prompt)
    return prompt.replace(INSTRUCTION, "Answer with one company name."), companies[f[x]]
