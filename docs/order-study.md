# When four rotations miss a failure

[Back to the main study](../README.md) · [Raw decisions](../results/exams/orders.csv) · [Evaluation code](../clinicalreason/bench/permutations.py)

Rotating four choices puts each answer in every position once. It leaves the other choices in the same circular order. Testing all 24 permutations varies both the correct position and the order of the three distractors.

## Protocol

Use the unmodified Qwen2.5-0.5B-Instruct model on CPU. Starting after the 128 MedQA test records used in the main comparison, take the next 32 eligible stems in the same hash order. Exclude likely order references using the [existing text filter](../clinicalreason/bench/audit.py). This is an exploratory check on a disjoint set. It cannot exclude pretraining overlap, and the phrase filter can miss context-dependent options.

For each question, score A, B, C and D at the next token. Prompts of equal length share the prefix cache until their first differing token. Unequal lengths use a padded forward pass. The model runs in BF16. This check scores the frozen decoder directly, independently of the LoRA feature cache.

```mermaid
flowchart LR
    Q["32 new questions"] --> P["24 orders each"]
    P --> M["Score four letters"]
    M --> S["Displayed position"]
    M --> I["Original answer identity"]
    S --> B["Position counts"]
    I --> R["Correct in every order?"]
```

## Two counterexamples

| Question ID prefix | Original | Four rotations | All arrangements |
|:--|--:|--:|--:|
| 2044fb57d3 | 1/1 | 4/4 | 19/24 |
| 232a79e463 | 1/1 | 4/4 | 22/24 |
| 243d742faa | 1/1 | 4/4 | 24/24 |

These are the three questions that passed all four rotations. The first two each have errors outside those rotations. Only the last passed every arrangement. Two questions received the same answer identity in all 24 arrangements, one consistently right and one consistently wrong.

## Position effects

Every answer is correct in each displayed position exactly six times per question. This balances the answer key by construction.

| Correct position | Opportunities | Correct decisions | Accuracy | Model chose position |
|:--|--:|--:|--:|--:|
| A | 192 | 61 | 31.8% | 165 |
| B | 192 | 129 | 67.2% | 395 |
| C | 192 | 38 | 19.8% | 111 |
| D | 192 | 41 | 21.4% | 97 |

The model got 269 of 768 decisions right. The difference across positions is descriptive. Each question is its own cluster. Standard errors based on 768 independent trials would be misleading.

![Correctness across all arrangements](figures/permutations.svg)

## Replaying a decision

In [orders.csv](../results/exams/orders.csv), an order of BCDA means the displayed first option is the original B. If the model emits B, it chose the second displayed option, which is the original C. The evaluator compares that C with the original key. The last four columns contain the scores before softmax.

There were 52 ties for the highest score. The default rule takes the first maximum in displayed order. Giving credit whenever the correct letter was among tied maxima still leaves one question correct across all 24 orders. The [tests](../tests/test_permutations.py) check this counterfactual, every recorded decision and disjointness from the original evaluation IDs.

## Reproduce

With a local clone, verify the CSV without dependencies or network access.

```bash
python -m clinicalreason.bench.permutations
```

To run inference again after [installing the benchmark dependencies](reproduce.md), use a new output path to keep the published evidence intact.

```bash
python -m clinicalreason.bench.data --model qwen
python -m clinicalreason.bench.permutations --generate --output runs/recheck/orders.csv
```

Finite precision and different attention kernels may change close calls. To regenerate the README graphics from the archived runs, use `python -m clinicalreason.bench.figures`.
