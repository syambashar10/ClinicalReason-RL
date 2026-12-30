# ClinicalReason-RL

How often does a model choose the right queue for the wrong reason?

This experiment asks a policy to assign a fictional referral to a queue and cite the entry that supports its decision. A one-line rule determines which answers are valid. That makes it possible to check every proposed answer, including cases with several valid citations.

On a small recurrent language model, rewarding the queue alone produced **86.88% queue accuracy**. Requiring a valid citation brought the score for those same predictions down to **65.69%**. Training with a joint reward improved the joint score to **76.30%** with GRPO, even though queue accuracy fell.

All records and preference labels in the published runs are synthetic. The task models a bookkeeping rule. It has no diagnostic meaning and should never be used for patient care.

## Inspect a prediction

Open [the case viewer](results/index.html) locally after downloading the repository. Switch between seeds, step through disagreements or filter for records where history changes the answer. The [language model viewer](results/language/index.html) uses the same cases. Both work offline.

| Channel | Earlier | Current | Priority |
|:--|--:|--:|--:|
| A | 0 | 1 | 2 |
| B | 1 | 1 | 1 |
| C | 2 | missing | excluded |

A rise from 0 to 1 raises the priority to 2. Otherwise the current reading determines the priority. With no earlier reading there is no bonus. The highest priority wins. In this example the answer is queue 2, citing A's current reading. An earlier reading alone cannot serve as evidence. Any tied winner is valid.

## Results

Each cell is a mean over training seeds. Joint accuracy requires the correct queue and a supporting citation. Too low counts all predictions below the required queue, divided by all cases. The last two columns give joint accuracy on 103 history-dependent cases and the other 921 cases.

### Transformer encoder · five seeds

| Method | Joint | Queue | Too low | History needed | Other |
|:--|--:|--:|--:|--:|--:|
| sft | 80.82% | 82.68% | 5.51% | 37.09% | 85.71% |
| continued | 89.82% | 92.29% | 2.29% | 64.27% | 92.68% |
| ppo | 90.27% | 90.31% | 9.38% | 6.41% | 99.65% |
| grpo | 90.37% | 90.47% | 9.02% | 9.32% | 99.44% |
| route_only | 90.25% | 91.37% | 4.08% | 48.93% | 94.88% |
| preference | 90.39% | 91.27% | 4.94% | 42.33% | 95.77% |
| balanced | 87.89% | 89.75% | 0.53% | 81.17% | 88.64% |

GRPO passed almost every case where the latest readings were sufficient. It failed over 90% of the cases that required history. Continuing supervised training reached almost the same aggregate score while getting far more of those cases right.

The balanced run samples each group equally. Its history score rose from 9.32% to 81.17%, at a cost of 2.48 percentage points overall. This follow-up was designed after inspecting errors on this split. Treat it as an exploratory result. A new split would be needed for confirmation.

### Recurrent language model · three seeds

| Method | Joint | Queue | Too low | History needed | Other |
|:--|--:|--:|--:|--:|--:|
| sft | 63.96% | 71.94% | 8.69% | 50.81% | 65.44% |
| continued | 72.69% | 76.73% | 5.92% | 66.34% | 73.40% |
| ppo | 76.40% | 79.62% | 13.12% | 68.28% | 77.31% |
| grpo | 76.30% | 79.20% | 13.12% | 67.96% | 77.23% |
| route_only | 65.69% | 86.88% | 9.80% | 31.39% | 69.53% |
| preference | 75.26% | 80.63% | 10.29% | 66.67% | 76.22% |
| balanced | 67.42% | 68.85% | 0.00% | 95.79% | 64.24% |

The balanced language model rarely chose a lower queue because it favored the highest one. That failure is easy to miss if the only metric is the rate of low assignments. The two architectures use different training budgets. Compare methods within each table.

## Reproduce

Use Python 3.12 from the repository root. The reference runs used PyTorch 2.16.0 on CPU with one thread. No model download, account or API key is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python -m pytest -q
python -m clinicalreason.train --save --out runs/comparison
python -m clinicalreason.report runs/comparison
python -m clinicalreason.replay runs/comparison
python -m clinicalreason.train --language --seeds 7 19 43 --sft 140 --steps 40 --save --out runs/language
python -m clinicalreason.report runs/language
python -m clinicalreason.replay runs/language
```

In Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. A short smoke run uses `python -m clinicalreason.train --seeds 7 --steps 2 --sft 3 --out runs/smoke`. For a review without training, run `python -m clinicalreason.report results` or `python -m clinicalreason.report results/language`. The report checks saved actions against the rule and fails on metric discrepancies. The optional viewer logic test uses `node tests/viewer.mjs`.

[Experiment notes](METHODS.md) cover training, feedback collection, distributed execution and limitations. Per-seed scores, configurations and raw decisions live in [results](results).
