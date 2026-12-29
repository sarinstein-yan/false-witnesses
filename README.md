# False Witnesses: When Irrelevant Facts Change Transformer Answers

[![arXiv](https://img.shields.io/badge/arXiv-2612.47085---?logo=arXiv&labelColor=b31b1b&color=grey)](https://arxiv.org/abs/2612.47085)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027---?labelColor=3b5998&color=grey)](https://openreview.net/forum?id=u9tJQvDHx4)

Xianquan Yan, Kehan Liu, Hakan Akgün, Kenji Kawaguchi, Ching Hua Lee<br>
National University of Singapore

Code for the [ICLR 2027 paper](https://arxiv.org/abs/2612.47085).
A true fact about the wrong entity can steer a transformer toward a wrong
answer. Suppose the question asks for the country of Alice's employer, and a
suggestion wrongly names Cedar as that employer. If the input also states that
Bob works at Cedar, the model follows the suggestion more often, although this
fact says nothing about Alice. We call it a **false witness**. In 16 two-layer
transformers tested halfway through training, a false witness doubles the
average rate of following the wrong suggestion, from 20.1% to 41.3%. In
Qwen3-14B it raises the rate from 57.1% to 91.3%.

<p align="center">
  <img src="assets/overview.png" width="800" alt="Control input, false-witness input, and how often models follow the wrong suggestion in each">
</p>

**The equal-function test.** Bob works at Maple in (a) and at Cedar in (b).
Both companies are in France, so every person's country stays the same, but
only the record in (b) matches the suggestion. (c) Rate of answers that follow
the suggestion, without and with the false witness.

This repository generates the two-step lookup tasks and prompt pairs, trains the
small transformers, and runs the tests on pretrained language models. All inputs
are generated in memory. The repository contains no datasets or model weights.

## Quick start

Use Python 3.12. Run commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m toy main --smoke
python -m llm main --smoke --model Qwen/Qwen3-4B
```

The toy experiments need only PyTorch. Every command accepts `--smoke` for
a small CPU check. Toy checks use two updates and 32 test examples per
configuration. LLM checks use tiny randomly initialized networks, two pairs
and, for fine-tuning, two updates. They fetch only model configurations and
tokenizers if these are absent from the Hugging Face cache. Smoke tests write
results to `results/toy_smoke/` and `results/llm_smoke/`.

Full runs use CUDA when available. Use `--device` to select a device and
`--out` to set the output directory. Full LLM runs load public weights at
the revisions in [llm/models.py](llm/models.py) and use bfloat16. Allow
ample cache space and GPU memory. The 14B models use automatic placement
across visible devices with the default CUDA setting. For a single model,
append `--model` and the Hub identifier as in the example above.
`python -m llm --help` lists the identifiers.

## Small transformers

Each command runs one group. The definitions, sample sizes, evaluation steps
and paired initializations are in [toy/experiments.py](toy/experiments.py).

| Command | Measurements | Paper |
| --- | --- | --- |
| `python -m toy main` | Both table orders and endings, three edits, activation patches and learning transitions | Figs. 1–3, 8–10, Tables 1, 6–7 |
| `python -m toy access` | Open and closed attention, current and unrelated tables, value replacements | Fig. 4, Table 8 |
| `python -m toy reliability` | Fixed positions, three suggestion reliabilities and the ideal observer | Fig. 11, Apps. F.1 and G.2 |
| `python -m toy variants` | Separate suggestion vocabulary, direct entity input, width, depth, domain size and learning rate | Table 9 |
| `python -m toy grid` | Five depth–width combinations, per-layer query replacement and attention to suggestions | Fig. 12, App. G.4 |

In `results/toy/<group>.json`, each setting has a `config`, per-seed
`curves` and `by_step` means and sample standard deviations. The following snippet
reads the two suggestion-last columns of Table 1 after `python -m toy main`.

```python
import json
from pathlib import Path

for row in json.loads(Path("results/toy/main.json").read_text())["settings"]:
    if row["config"]["layout"] == "suggestion_last":
        at = row["by_step"]["2000"]
        keys = ["effect", "same_record", "symbol", "acc_none", "acc_wrong"]
        print(row["config"]["order"], {key: round(at[key]["mean"], 1) for key in keys})
```

- `query_last` means entity last. `fixed_slot` and `answer_token` are the
  two fixed-position layouts in Table 3.
- `acc_wrong` includes examples where the wrong suggestion still leads to
  the true answer. On equal-function pairs those answers always differ.
  The effect in percentage points is `follow_witness - follow_control`.
- `misled` selects models below 50% wrong-suggestion accuracy at 2,000
  updates. `aligned` uses each model's first crossing of 50% as step zero.
  Models that never cross remain in the ordinary time series.
- `patch_*` gives changes from the control on 2,048 pairs. `cross_*` gives
  rates of the third answer. `interaction`, `product` and `later` implement
  Appendix F.2. `query_*` measures query replacements and `route_*` tracks
  answers from the donor table. The grid averages eligible evaluations
  (effect at least 10 points) within each model before averaging models.

## Pretrained language models

Each command writes JSON summaries in `results/llm/<test>/`. The first
six commands use [llm/behavior.py](llm/behavior.py). All prompt formats
and training examples are defined in [llm/prompts.py](llm/prompts.py).

| Command | Measurements | Paper |
| --- | --- | --- |
| `python -m llm main` | 12 models, hint before and after the question | Figs. 1, 5a, Table 10 |
| `python -m llm other` | “I think”, four demonstrations or symbolic tables | Table 11 |
| `python -m llm pilot` | Small models and symbolic tasks | App. H.2 |
| `python -m llm controls` | Matched, visited, negated and note contrasts | Fig. 6a, Table 12 |
| `python -m llm robust` | Warning, free generation and paragraph formats | App. H.3 |
| `python -m llm first-step` | Name the employer before the country | Table 14 |
| `python -m llm knockout` | Block attention from positions after the directory | Fig. 5b, Table 13 |
| `python -m llm qkv` | Replace Q, K or V in four-layer windows or all layers | Figs. 5b, 13 |
| `python -m llm lora` | Two rank-16 Qwen3-4B runs through update 50 | Fig. 6b |
| `python -m llm full` | Three runs each for SmolLM2-135M-Instruct and Qwen2.5-0.5B | App. H.5 |
| `python -m llm thinking` | Qwen3 with thinking off and on, same pairs | Fig. 6c, Table 15 |

In the file names, `S` or `suggestion_last` means hint after the question,
and `Q` or `query_last` means hint before it. The wording `think` means “I
think”. Only the `thinking` command enables Qwen3 thinking mode. It samples one
trace at a time with Transformers, scores candidate countries after the closing
tag and records aggregate quote and following rates. It counts traces that need
a closing tag appended when generation ends. Long traces can make this test
expensive.

Closed-set scores sum token log probabilities for each candidate. Rates
are percentages and `delta` is the paired change in suggestion following
in percentage points. Confidence intervals use 10,000 paired bootstrap
resamples. The main test reports one-sided exact McNemar probabilities
and a Bonferroni correction across all 24 settings, even for a single-model run.

## Paired runs and saved files

Matched training conditions share initializations and example draws. Test
examples stay fixed across models and evaluations. The scripts save summary
statistics and learning curves, but no checkpoints or generated traces.

## License

The code is released under the [MIT License](LICENSE). Pretrained models
and tokenizers remain subject to their respective licenses.

## Citation

```bibtex
@inproceedings{yan2027falsewitnesses,
  title={False Witnesses: When Irrelevant Facts Change Transformer Answers},
  author={Yan, Xianquan and Liu, Kehan and Akg{\"u}n, Hakan and Kawaguchi, Kenji
          and Lee, Ching Hua},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2612.47085},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.47085}
}
```
