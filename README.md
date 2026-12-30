![ClinicalReason-RL. The correct option moves, but Qwen keeps selecting the second position on MedQA question 23.](docs/figures/order.svg)

[**Read the technical report**](docs/ClinicalReason-Report.pdf) &nbsp; · &nbsp; [Download the interactive scorecard](https://github.com/syambashar10/ClinicalReason-RL/raw/refs/heads/main/docs/scorecard.html) &nbsp; · &nbsp; [Reproduce the study](docs/reproduce.md) &nbsp; · &nbsp; [Inspect the data](results/exams)

On question 23, Qwen chose the second position four times. That answer was correct the first time. As the choices moved, the model picked a different answer each time.

How often would a conventional accuracy score miss this behavior?

## Four ways to ask the same question

Qwen2.5-0.5B-Instruct got **37 of 128** MedQA questions right in the original order. Only **14** stayed correct through all four rotations. The score actually rose to 46 on the second pass, even as some of the original successes disappeared.

![Four rows of Qwen predictions. Fourteen questions were always correct, 69 sometimes correct and 45 never correct.](docs/figures/stability.svg)

Green marks a correct response. Each column follows the same question across the four rows. The letters identify the original choices, so BCDA moves the original second choice to the front.

## Are four rotations enough?

A separate check used **32 additional questions** and every possible arrangement of the four choices. Qwen got 11 right in the original order, three right in all four rotations and just **one right in all 24 orders**. The model chose the second position 395 times in 768 decisions.

![32 questions by 24 arrangements, grouped by the position of the correct answer. The second position has the most correct responses.](docs/figures/permutations.svg)

The 768 decisions come from 32 questions. Each question contributes 24 related measurements. The [follow-up analysis](docs/order-study.md) covers ties, the effect of position and two questions that passed the four-rotation check but failed the full test.

## Did post-training help?

The main experiment compares Qwen and SmolLM2 on MedQA and MedMCQA. It uses rank-8 LoRA on the final MLP projection, with a separate 4-bit NF4 run for SmolLM2. The three seeds share a fixed evaluation set. The table reports Qwen accuracy after averaging probabilities across seeds.

| Training method | MedQA · original | MedQA · all four correct | MedMCQA · original |
|:--|--:|--:|--:|
| Always select A | 32.0% | 0.0% | 34.4% |
| Base model | 28.9% | 10.9% | 32.8% |
| Supervised fine-tuning | 29.7% | 9.4% | 31.2% |
| Continued supervised training | 29.7% | 10.9% | 32.8% |
| DPO | 30.5% | 4.7% | 27.3% |
| PPO | 29.7% | 4.7% | 31.2% |
| GRPO | 26.6% | 3.9% | 32.0% |
| GRPO without KL penalty | 29.7% | 3.9% | 32.0% |
| GRPO with balanced letters | 25.0% | 5.5% | 32.0% |

DPO gained one correct MedQA answer over continued supervised training in the original order. Across all four orders it retained six correct answers, compared with fourteen for continued supervision. No DPO, PPO or GRPO comparison showed a statistically reliable advantage over continued supervision after correcting for multiple comparisons.

[Paired tests](results/exams/qwen-comparisons.csv) · [Order audit](results/exams/qwen-audit.csv) · [Study design and adapter diagram](docs/design.md) · [Full results](results/exams)

## Check the findings locally

The 24-order check uses only the Python standard library. The full numerical audit requires NumPy and SciPy. Neither command needs model weights or a GPU.

```bash
git clone https://github.com/syambashar10/ClinicalReason-RL.git
cd ClinicalReason-RL
python -m clinicalreason.bench.permutations
python -m pip install numpy scipy
python -m clinicalreason.bench.snapshot check
```

Open [docs/scorecard.html](docs/scorecard.html) locally to inspect individual predictions. The README example is question 23 under Qwen, MedQA, Base. The 24-order follow-up has its own question selector.

## Scope

These are small exam samples. A correct answer letter provides limited evidence about reasoning. The training data of the original models may include exam questions. Scores use cached features, and the [direct replay checks](docs/design.md#adapter-boundary) found some differences in close decisions. This project has no clinical application.

The [earlier synthetic study](SYNTHETIC.md) asks whether a policy can cite evidence for a decision under an explicit rule. Its generated data and results are separate from the exam experiments.
