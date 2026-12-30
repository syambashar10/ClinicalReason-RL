# ClinicalReason-RL

**When a model picks the right answer, will it still pick it after the choices move?**

On 128 MedQA questions, Qwen2.5-0.5B-Instruct got 37 answers right in their original order. Only 14 remained correct across four cyclic orders. A 4-bit SmolLM2 checkpoint scored 41 out of 128 by choosing A every time.

[Technical report](docs/ClinicalReason-Report.pdf) · [Offline scorecard](docs/scorecard.html) · [Reproduction guide](docs/reproduce.md) · [Methods](docs/design.md)

Download the HTML file and open it locally. Pick a model, exam and method. Each square shows one question and the selected answer after each rotation. No server or API key is required.

## What changed after training?

The table uses Qwen and the original choice order. Each column covers 128 disjoint questions. Trained rows average the probabilities of three seeds before selecting an answer.

| Method | MedQA | MedMCQA |
|:--|--:|--:|
| Always A | 32.0% | 34.4% |
| Base model | 28.9% | 32.8% |
| Supervised fine-tuning | 29.7% | 31.2% |
| Continued supervised training | 29.7% | 32.8% |
| DPO | 30.5% | 27.3% |
| PPO | 29.7% | 31.2% |
| GRPO | 26.6% | 32.0% |
| GRPO without KL | 29.7% | 32.0% |
| GRPO with balanced letters | 25.0% | 32.0% |

The experiments found no statistically reliable gain over continued supervised training after multiple-comparison correction. Answer letters were unevenly distributed. Even a fixed response could look competitive. [Paired outcomes](results/exams/qwen-comparisons.csv) show how often one method corrected another's mistakes.

These are exploratory results on small, deterministic subsets. The task measures four-way answer selection. No clinical use or patient outcome prediction is supported.

## Verify the results

With Python 3.12, the numerical audit needs only NumPy and SciPy.

```bash
python -m pip install numpy scipy
python -m clinicalreason.bench.snapshot check
```

This replays analysis from the saved predictions and compares the generated tables with the published CSVs. For a full training run, see [reproduction](docs/reproduce.md).

## Project map

- [Input pipeline](clinicalreason/bench/data.py) verifies pinned source files, filters ambiguous records and removes duplicate question stems.
- [Frozen feature extraction](clinicalreason/bench/extract.py) batches prompts by length and caches two tensors per prompt.
- [Training](clinicalreason/bench/fit.py) runs matched optimizer budgets and exports PEFT-compatible adapters.
- [Statistics](clinicalreason/bench/analyze.py) and the [order audit](clinicalreason/bench/audit.py) work on saved predictions.
- [Evidence](results/exams) includes probabilities, loss traces, settings and replay checks. The base models and question text stay outside Git.
- [Synthetic study](SYNTHETIC.md) isolates a different problem. Can a policy cite evidence for the queue it picks? Its exhaustive verifier and simulated preference experiment remain available separately.
