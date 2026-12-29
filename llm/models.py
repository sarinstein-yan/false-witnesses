"""Pretrained models, loaded by their official Hugging Face names in bfloat16."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Nominal size (billions of parameters), the name used in the tables and the Hugging Face
# commit of the weights and tokenizer.
MODELS = {
    "Qwen/Qwen2.5-1.5B-Instruct": (1.5, "Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "Qwen/Qwen2.5-3B-Instruct": (3.1, "Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "Qwen/Qwen2.5-7B-Instruct": (7.6, "Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "Qwen/Qwen3-4B": (4.0, "Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "Qwen/Qwen3-8B": (8.2, "Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "microsoft/Phi-3.5-mini-instruct": (
        3.8,
        "Phi-3.5-mini-instruct",
        "2fe192450127e6a83f7441aef6e3ca586c338b77",
    ),
    "mistralai/Mistral-7B-Instruct-v0.3": (
        7.3,
        "Mistral-7B-Instruct-v0.3",
        "c170c708c41dac9275d15a8fff4eca08d52bab71",
    ),
    "allenai/OLMo-2-1124-7B-Instruct": (
        7.3,
        "OLMo-2-1124-7B-Instruct",
        "470b1fba1ae01581f270116362ee4aa1b97f4c84",
    ),
    "ibm-granite/granite-3.1-8b-instruct": (
        8.2,
        "Granite-3.1-8B-Instruct",
        "4009206d5fc95d2e65a7b7633e159d6e97e25d35",
    ),
    "tiiuae/Falcon3-7B-Instruct": (7.5, "Falcon3-7B-Instruct", "1e57a0ecd176c7c139f289c60a74e57f887c3dfb"),
    "Qwen/Qwen2.5-14B-Instruct": (14.8, "Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"),
    "Qwen/Qwen3-14B": (14.8, "Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "HuggingFaceTB/SmolLM2-135M-Instruct": (
        0.135,
        "SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    ),
    "Qwen/Qwen2.5-0.5B": (0.5, "Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "Qwen/Qwen2.5-0.5B-Instruct": (0.5, "Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": (
        1.1,
        "TinyLlama-1.1B-Chat",
        "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    ),
}

# Prompts per forward pass in the main test and the matching-relation controls
# (zero-shot; halved with four solved examples).
MAIN_BATCH = {
    "Qwen/Qwen2.5-1.5B-Instruct": 24,
    "Qwen/Qwen2.5-3B-Instruct": 24,
    "Qwen/Qwen2.5-7B-Instruct": 32,
    "Qwen/Qwen3-4B": 32,
    "Qwen/Qwen3-8B": 24,
    "microsoft/Phi-3.5-mini-instruct": 32,
    "mistralai/Mistral-7B-Instruct-v0.3": 24,
    "allenai/OLMo-2-1124-7B-Instruct": 24,
}


def name(model):
    return MODELS[model][1]


def revision(model):
    return MODELS[model][2]


def batch_size(model, shots=0, main=False):
    """Prompts per forward pass. bfloat16 scores depend slightly on the batch composition."""
    size = MODELS[model][0]
    batch = MAIN_BATCH[model] if main else 24 if size < 7 else 8 if size < 10 else 4
    return batch // 2 if shots else batch


def tiny_config(model):
    """The model's own architecture with four layers of width 64 (random weights, --smoke)."""
    config = AutoConfig.from_pretrained(model, revision=revision(model), token=False)
    config.update(
        dict(
            num_hidden_layers=4,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_scaling=None,
            sliding_window=None,
        )
    )
    return config


def load(model, device, attention="sdpa", smoke=False):
    """Tokenizer (left padding) and model in eval mode, at the pinned commit. Models above
    10B parameters are split over the visible GPUs."""
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision(model), token=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = dict(torch_dtype=torch.float32 if smoke else torch.bfloat16, attn_implementation=attention)
    if smoke:
        network = AutoModelForCausalLM.from_config(tiny_config(model), **kwargs).to(device)
    elif MODELS[model][0] > 10 and device == "cuda":
        network = AutoModelForCausalLM.from_pretrained(
            model, revision=revision(model), token=False, device_map="auto", **kwargs
        )
    else:
        network = AutoModelForCausalLM.from_pretrained(
            model, revision=revision(model), token=False, **kwargs
        ).to(device)
    return network.eval(), tokenizer


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def select(args, settings):
    """Settings have model ids as their first field."""
    selected = [row for row in settings if args.model is None or row[0] == args.model]
    if not selected:
        raise SystemExit(f"No {args.test} setting for {args.model}")
    return selected
