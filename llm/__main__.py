"""Pretrained model experiments in Section 7 and Appendix H."""

import argparse
from pathlib import Path

import torch

from . import behavior, finetune, mechanism, models, thinking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=(*behavior.TESTS, "knockout", "qkv", "lora", "full", "thinking"))
    parser.add_argument("--model", choices=tuple(models.MODELS), help="run only this model in the test")
    parser.add_argument("--device", default=models.default_device())
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument(
        "--smoke", action="store_true", help="tiny random networks on CPU with actual tokenizers"
    )
    args = parser.parse_args()
    if args.smoke:
        args.device = "cpu"
        torch.set_num_threads(2)
    args.out = args.out or Path("results") / ("llm_smoke" if args.smoke else "llm") / args.test
    torch.manual_seed(42)
    if args.test in behavior.TESTS:
        behavior.run(args)
    elif args.test in ("knockout", "qkv"):
        mechanism.run(args)
    elif args.test == "thinking":
        thinking.run(args)
    else:
        finetune.run(args)


if __name__ == "__main__":
    main()
