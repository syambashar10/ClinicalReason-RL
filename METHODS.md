# Experiment notes

## Data and evaluation

The generator enumerates six fields with four symbols each. Each of three channels has an earlier reading and a current reading. There are 4,096 combinations. Removing the 64 with no current reading leaves 4,032 distinct records. A fixed permutation (seed 314) assigns 512 to demonstrations, 2,496 to rollouts and 1,024 to evaluation. No exact record appears twice. Channel permutations can cross partitions, so the experiment measures interpolation over a fixed grammar.

The output space has 18 actions. Each action encodes a queue and one citation as `6 * queue + field_index`. The columns in order are A old, A now, B old, B now, C old, C now. An independent test enumerates all 72,576 record/action combinations. Demonstrations choose the first valid citation when several tie. The verifier accepts any valid one.

Greedy decoding picks the joint action with maximum probability. Scores include per-queue joint accuracy, the fraction of predictions whose cited field supports the proposed queue, and the total probability mass assigned to valid actions. The history subset consists of cases where the rule changes the queue relative to the largest current reading. It does not include cases where history changes only the valid citations.

## Models

The encoder has 8,996 parameters. It adds learned field vectors to reading embeddings and uses one four-head self-attention layer. Each field produces three logits. The value head reads the mean hidden state.

The language model uses a 13-token vocabulary, a 32-dimensional embedding and a 64-unit GRU. It first learns next-token prediction on unlabeled rollout prompts for 100 updates. A typical prompt is `referral A_old 0 A_now 1 B_old 1 B_now 1 C_old 2 C_now missing queue`. Constrained decoding scores the three possible queue tokens and then the six possible field tokens after the fixed separator `cite`. The log probabilities add. Exact enumeration avoids sampling noise during evaluation. This model learns a small controlled language from scratch. It has no general medical knowledge.

## Optimization

Each arm starts from the same supervised weights for a given seed. AdamW uses a learning rate of 0.002 for supervised initialization and 0.0006 thereafter. Gradient norms are clipped at 1. A rollout uses 48 records with eight sampled actions per record and three updates against frozen rollout probabilities. The policy objective uses a clipped probability ratio with radius 0.2 and an exact forward KL penalty of 0.04 against the supervised reference.

| Arm | Update |
|:--|:--|
| sft | Negative log likelihood on demonstrations |
| continued | More supervised updates on those demonstrations, matching the number of optimizer steps in the policy arms |
| ppo | One-step clipped actor-critic with a learned state baseline and squared return error |
| grpo | Joint binary reward centered and scaled within each group of eight, zero advantage for constant groups |
| route_only | GRPO with credit for the queue regardless of citation |
| preference | GRPO on a fitted pairwise utility |
| balanced | Joint GRPO with 24 history-dependent and 24 other records per batch |

This is a contextual bandit. No intermediate reasoning steps, long-horizon credit assignment or free-form answers are evaluated. The balanced sampler uses the known rule during training. The extended supervised arm matches update counts only. It sees fewer distinct records than the rollout arms.

## Pairwise feedback

The published comparison uses 19,968 simulated pairs with preference seed 600. The simulator samples a winner from the logistic difference in utility. Features are correct queue, supported queue, assignment too low and blank citation. Their generating weights are 1.5, 1, -1 and -0.6. A ridge-regularized Bradley–Terry model estimates weights from pair outcomes. It receives rule-derived features, so it cannot demonstrate independent discovery of a preference function.

To replace simulated outcomes with reviewer choices, run the following from the project root.

```bash
mkdir reviews
python -m clinicalreason.review reviews/first.csv
python -m clinicalreason.train --preferences reviews/first.csv --out runs/reviewed
```

Choose the better supported answer under the fictional rule. Mark equivalent answers as ties and skip uncertain comparisons. The collector shows candidates in random order without a model name. Only the rollout partition is eligible. The loader rejects duplicate or invalid case IDs. A small number of labels is suitable for testing the workflow only. Record the rubric, sample size and reviewer agreement before interpreting results. No human feedback was collected for the included experiments.

## Execution and artifacts

For each seed the trainer writes action arrays, score tables and training traces. Traces record the local rank-zero batch when distributed. The optional `--save` flag retains state dictionaries for replay. Output directories are reused, so choose a fresh directory for each configuration. Numerical differences across libraries and hardware can change marginal decisions. Replay compares exact greedy actions.

The reference run used a single CPU process. A two-worker smoke check is configured in CI. Local networking restrictions prevented a multi-process run here. CUDA and NCCL paths are unverified. On a suitable installation use one process per GPU.

```bash
python -m torch.distributed.run --standalone --nproc-per-node 2 -m clinicalreason.train --device cuda --seeds 7 --out runs/gpu
```

Each rank samples independent batches and synchronizes gradients. The effective batch grows with the worker count. A distributed run is a different experiment.

## Reading the numbers

All seeds share one split. The tables describe those runs only. Small differences in aggregate accuracy do not establish a ranking. The strongest next test is to hold out entire families of records, predefine the sampling ratio and repeat the comparison on unseen channel orderings.

The clipped objective follows [Schulman et al.](https://arxiv.org/abs/1707.06347). Group normalization adapts the idea in [DeepSeekMath](https://arxiv.org/abs/2402.03300) to a finite action space.
