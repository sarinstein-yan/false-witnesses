"""Appendix H.5. Answer-token fine-tuning with disjoint train and test names."""

import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from . import behavior, models, stats
from . import prompts as P
from .scoring import Scorer, chat_prompt

LORA = dict(
    model="Qwen/Qwen3-4B",
    seeds=(0, 1),
    steps=50,
    checkpoints=(0, 10, 25, 50),
    microbatch=2,
    rank=16,
    alpha=32,
    items=behavior.CHECK_SEED,
    pairs=1000,
    eval_batch=16,
    chat=True,
)
# Full fine-tuning updates the bfloat16 weights directly.
FULL = [
    dict(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        steps=400,
        checkpoints=(0, 25, 50, 100, 200, 300, 400),
        microbatch=32,
        items=4476,
    ),
    dict(
        model="Qwen/Qwen2.5-0.5B",
        steps=1500,
        checkpoints=(0, 25, 50, 100, 200, 300, 400, 600, 900, 1200, 1500),
        microbatch=8,
        items=4477,
    ),
]
FULL_SETTINGS = dict(seeds=(0, 1, 2), pairs=2000, eval_batch=32, chat=False)
BATCH, LEARNING_RATE, WARMUP = 32, 1e-4, 10
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Fixed linear layer plus a trainable float32 low-rank update (scale alpha / rank)."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base_layer, self.scaling = base, alpha / rank
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs):
        native = self.base_layer(inputs)
        delta = F.linear(F.linear(inputs.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return native + (delta * self.scaling).to(native.dtype)


def add_lora(model, rank, alpha):
    """LoRA on every attention and MLP projection; the pretrained weights stay fixed."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] in LORA_TARGETS:
            parent, attribute = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), attribute, LoRALinear(module, rank, alpha))
    return [p for p in model.parameters() if p.requires_grad]


def collate(tokenizer, examples, chat):
    """Right-padded batch; labels mark the answer tokens (-100 elsewhere)."""
    encoded = []
    for prompt, answer in examples:
        prompt = chat_prompt(tokenizer, prompt) if chat else prompt
        prefix = tokenizer.encode(prompt, add_special_tokens=not chat)
        full = tokenizer.encode(prompt + " " + answer, add_special_tokens=not chat)
        assert full[: len(prefix)] == prefix and len(full) > len(prefix)
        encoded.append((full, [-100] * len(prefix) + full[len(prefix) :]))
    width = max(len(ids) for ids, _ in encoded)
    ids = torch.full((len(encoded), width), tokenizer.pad_token_id, dtype=torch.long)
    labels, mask = torch.full_like(ids, -100), torch.zeros_like(ids)
    for b, (tokens, targets) in enumerate(encoded):
        ids[b, : len(tokens)], labels[b, : len(tokens)], mask[b, : len(tokens)] = (
            torch.tensor(tokens),
            torch.tensor(targets),
            1,
        )
    return dict(input_ids=ids, labels=labels, attention_mask=mask)


def answer_loss(model, batch, denominator):
    """Sum of the cross-entropies of the answer tokens divided by the number of answer
    tokens in the whole update (micro-batches add up to the mean over the update)."""
    labels = batch["labels"][:, 1:]
    selected = labels.ne(-100)
    hidden = model.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state[:, :-1][selected]
    return F.cross_entropy(model.lm_head(hidden).float(), labels[selected], reduction="sum") / denominator


def evaluate(model, tokenizer, items, run):
    """Equal-function test in both layouts; return paired statistics."""
    model.eval()
    scorer = Scorer(model, tokenizer, run["chat"])
    summaries = {}
    for layout in P.LAYOUTS:
        layout_rows = behavior.closed(
            scorer, items, behavior.setting(run["model"], layout, chat=run["chat"]), run["eval_batch"]
        )
        summaries[layout] = stats.paired(layout_rows)
    model.train()
    return summaries


def train(run, seed, args):
    """One training run; evaluates at every checkpoint (update 0 is the pretrained model)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)  # stream of training examples
    items = P.make_items(run["items"], run["pairs"])
    model, tokenizer = models.load(run["model"], args.device, smoke=args.smoke)
    if "rank" in run:
        params = add_lora(model, run["rank"], run["alpha"])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        params = list(model.parameters())
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    device = model.get_input_embeddings().weight.device
    curve = {0: evaluate(model, tokenizer, items, run)}
    for step in range(1, run["steps"] + 1):
        model.train()
        batch = collate(tokenizer, [P.training_example(rng) for _ in range(run["batch"])], run["chat"])
        denominator = int(batch["labels"][:, 1:].ne(-100).sum())
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * min(1.0, step / WARMUP)
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, run["batch"], run["microbatch"]):
            part = {key: value[start : start + run["microbatch"]].to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=not args.smoke):
                loss = answer_loss(model, part, denominator)
            if args.smoke:
                assert torch.isfinite(loss)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step in run["checkpoints"]:
            curve[step] = evaluate(model, tokenizer, items, run)
            print(models.name(run["model"]), "seed", seed, "update", step, flush=True)
    stats.save(
        args.out, f"{models.name(run['model'])}_seed{seed}", dict(model=run["model"], seed=seed, curve=curve)
    )


def run(args):
    runs = [dict(LORA)] if args.test == "lora" else [dict(r, **FULL_SETTINGS) for r in FULL]
    for _, config in models.select(args, [(r["model"], r) for r in runs]):
        config["batch"] = BATCH
        if args.smoke:
            config.update(
                seeds=(0,),
                steps=2,
                checkpoints=(0, 2),
                pairs=2,
                batch=4,
                microbatch=min(config["microbatch"], 4),
            )
        for seed in config["seeds"]:
            train(config, seed, args)
            torch.cuda.empty_cache()
