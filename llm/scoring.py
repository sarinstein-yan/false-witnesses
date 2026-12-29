"""Closed-set answer scores, free greedy generation and answer parsing."""

import re

import torch
from transformers import GenerationConfig


def chat_prompt(tokenizer, text):
    """The model's own chat template around one user message (Qwen3: thinking disabled)."""
    return tokenizer.apply_chat_template(
        [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def finish(row, scores):
    """Prediction = candidate with the highest total log-probability."""
    prediction = max(scores, key=scores.get)
    row.update(
        prediction=prediction, correct=prediction == row["answer"], following=prediction == row["suggested"]
    )
    return row


class Scorer:
    """Scores prompts with one model. Chat prompts use the chat template; completion
    prompts start with the tokenizer's special tokens. Identical prompts are scored once."""

    def __init__(self, model, tokenizer, chat=True):
        self.model, self.tokenizer, self.chat = model, tokenizer, chat
        self.device = model.get_input_embeddings().weight.device
        self.cache = {}

    def wrap(self, text):
        return chat_prompt(self.tokenizer, text) if self.chat else text

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=not self.chat)

    def _pad(self, sequences):
        batch = self.tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt").to(
            self.device
        )
        batch["position_ids"] = batch["attention_mask"].long().cumsum(-1).sub(1).clamp(min=0)
        return batch

    @torch.inference_mode()
    def scores(self, prompts, choices, batch_size):
        """For each prompt, {label: log P(" " + label | prompt)} summed over the label's tokens.
        Prompts are batched in order of length (left padding)."""
        missing = [
            i for i, key in enumerate(zip(prompts, map(tuple, choices), strict=True)) if key not in self.cache
        ]
        prefixes, suffixes = [], []
        for i in missing:
            prefix = self.encode(prompts[i])
            suffix = {}
            for label in choices[i]:
                full = self.encode(prompts[i] + " " + label)
                assert full[: len(prefix)] == prefix and len(full) > len(prefix), label
                suffix[label] = full[len(prefix) :]
            prefixes.append(prefix)
            suffixes.append(suffix)
        order = sorted(range(len(missing)), key=lambda k: len(prefixes[k]))
        single = all(len(ids) == 1 for suffix in suffixes for ids in suffix.values())
        results = {}
        for start in range(0, len(order), batch_size):
            part = order[start : start + batch_size]
            batch = self._pad([prefixes[k] for k in part])
            # Multi-token labels continue from the cached prompt, one token per step.
            output = self.model(**batch, use_cache=not single, logits_to_keep=1)
            logp = output.logits[:, -1].float().log_softmax(-1)
            branches = []
            for b, k in enumerate(part):
                results[k] = {label: float(logp[b, ids[0]]) for label, ids in suffixes[k].items()}
                branches += [(b, k, label, ids) for label, ids in suffixes[k].items() if len(ids) > 1]
            if not branches:
                continue
            select = torch.tensor([branch[0] for branch in branches], device=self.device)
            cache = output.past_key_values
            cache.batch_select_indices(select)
            mask = batch["attention_mask"].index_select(0, select)
            lengths = batch["attention_mask"].sum(-1).index_select(0, select)
            depth = 1
            while branches:
                previous = torch.tensor([[ids[depth - 1]] for _, _, _, ids in branches], device=self.device)
                mask = torch.cat((mask, torch.ones_like(previous)), dim=-1)
                output = self.model(
                    input_ids=previous,
                    attention_mask=mask,
                    position_ids=(lengths + depth - 1)[:, None],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                logp = output.logits[:, -1].float().log_softmax(-1)
                keep = []
                for b, (_, k, label, ids) in enumerate(branches):
                    results[k][label] += float(logp[b, ids[depth]])
                    if len(ids) > depth + 1:
                        keep.append(b)
                if not keep:
                    break
                select = torch.tensor(keep, device=self.device)
                cache = output.past_key_values
                cache.batch_select_indices(select)
                mask, lengths = mask.index_select(0, select), lengths.index_select(0, select)
                branches = [branches[b] for b in keep]
                depth += 1
        for k, i in enumerate(missing):
            self.cache[prompts[i], tuple(choices[i])] = results[k]
        return [self.cache[prompt, tuple(labels)] for prompt, labels in zip(prompts, choices, strict=True)]

    @torch.inference_mode()
    def generate(self, prompts, batch_size, max_new_tokens=8):
        """Greedy continuation of each prompt (at most 8 generated tokens, no logit penalties)."""
        eos = self.model.generation_config.eos_token_id
        config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id if eos is None else eos,
        )
        encoded = [self.encode(prompt) for prompt in prompts]
        order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
        texts = [None] * len(prompts)
        for start in range(0, len(order), batch_size):
            part = order[start : start + batch_size]
            batch = self.tokenizer.pad(
                {"input_ids": [encoded[i] for i in part]}, padding=True, return_tensors="pt"
            ).to(self.device)
            output = self.model.generate(**batch, generation_config=config, use_model_defaults=False)
            width = batch["input_ids"].shape[1]
            for b, i in enumerate(part):
                texts[i] = self.tokenizer.decode(output[b, width:].tolist(), skip_special_tokens=True)
        return texts


def parse_country(text, labels):
    """Earliest candidate that occurs as a whole word (any case); 'other' if none."""
    hits = []
    for label in labels:
        match = re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text, flags=re.IGNORECASE)
        if match:
            hits.append((match.start(), label))
    return min(hits)[1] if hits else "other"
