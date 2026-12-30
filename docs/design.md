# Measurement and training protocol

## Inputs

| Asset | Source | Use |
|:--|:--|:--|
| MedQA | [Four-option USMLE release](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | Train and test |
| MedMCQA | [Public parquet release](https://huggingface.co/datasets/openlifescienceai/medmcqa) | Train and validation, single-answer only |
| Qwen | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | BF16 |
| SmolLM2 | [135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | BF16 and double-quantized NF4 |

The uploader identifies the MedQA derivative as CC BY 4.0. MedMCQA and both model repositories list Apache 2.0. Consult the source terms before redistribution. The experiment reformats prompts and rotates response options. Question text and backbone files are excluded from the release. Revision IDs live in [data.py](../clinicalreason/bench/data.py) and the file hashes in [assets.json](../clinicalreason/bench/assets.json).

Normalize stems with Unicode NFKC, case folding and removal of non-word characters. Keep the first occurrence of each stem with four distinct nonempty choices and a valid answer. Process MedQA before MedMCQA and held-out splits before training splits. Exclude **all** previously accepted keys, including those outside the sample. Sort within each partition by the SHA-256 of the normalized stem. Take 128 per source per split and interleave sources. The first 64 training items from each source form the warm start. The rest feed the second stage. Exact-stem screening cannot detect paraphrases, common underlying cases or exposure during model pretraining.

## Adapter boundary

Let u be the input to the final MLP down projection and z the pre-normalization residual after the frozen projection. Store both at the final prompt token. With rank 8 and alpha 16, the updated residual is `z + 2 B A u`. Apply the frozen RMSNorm and score just the four vocabulary rows for A, B, C and D. Each is a single token. The adapter has 46,080 trainable policy parameters on Qwen and 16,896 on SmolLM2. PPO has a separate value head. QLoRA here means an NF4 frozen SmolLM2 backbone with a trainable last-projection LoRA adapter.

This shortcut applies only at that boundary. Changing earlier layers would invalidate the cache. It avoids a full decoder pass at every update but leaves little capacity to learn domain knowledge. CPU extraction uses BF16, and the final cached calculation uses float32. Direct inference may round operations differently. A tiny float32 Qwen test checks exact algebra to a tolerance of 1e-6. For the first 16 evaluation records, direct seed-7 GRPO replay agreed on 16 Qwen, 13 SmolLM2 and 15 NF4 decisions. Replay is a limited check. The tables use the cached path.

## Controls and rewards

Each configuration uses seeds 7, 19 and 43. For a given seed all supervised starts are identical. The frozen model is evaluated repeatedly for bookkeeping. It contributes one prediction per item. AdamW uses a learning rate of 0.0003, gradient clipping at 1 and a batch size of 16. SFT takes 16 updates. Every extended arm continues with the same optimizer for another 32 updates on 16 minibatches. Record sampling and action sampling have separate random generators. The second stage reuses each minibatch twice.

| Arm | Objective |
|:--|:--|
| Continued SFT | Cross-entropy on the keyed letter |
| DPO | Logistic preference loss with beta 0.2. Pair the key with the most probable incorrect choice under the SFT reference |
| PPO | Binary correctness reward minus a learned state baseline. Value regression weight 0.5 |
| GRPO | Binary correctness reward, centered and scaled within eight samples per question. Tied groups supply zero advantage |
| No KL | Same GRPO objective with the reference penalty removed |
| Balanced | Same GRPO objective, sampling four records per gold letter per batch |

PPO and GRPO use a one-step clipped likelihood ratio with radius 0.2 and exact forward KL over the four choices with weight 0.04 unless ablated. This is a contextual bandit. Neither free-form reasoning nor multistep actions are scored. The comparisons use keyed preferences, with no human annotators. The separate synthetic project has an optional human review workflow.

## Interpreting the tables

Average probabilities across seeds before selecting a letter. Map every rotated answer back to its original identity. Compare one left rotation for all models and all four cyclic orders for Qwen. A heuristic flags references such as “above” or “both A and B.” The filtered sensitivity analysis removes eight MedQA and two MedMCQA items. Some other items may still depend on order. Pooling averages aligned probabilities over four prompts and therefore costs four model evaluations.

Wilson intervals describe individual accuracies. The paired bootstrap resamples questions 10,000 times with seed 2026. McNemar's two-sided exact test uses only discordant pairs. Holm correction applies to DPO, PPO and GRPO versus continued SFT across both datasets, separately for each model and precision. Additional rotation tests, ablations and filtered analyses are exploratory. The reference split was examined during development, including a pilot in which rollout sampling and record sampling shared a generator. Pilot results do not enter the release tables. Balancing answer letters was introduced after that pilot.

For each method the score CSV includes macro recall, the sum-over-classes Brier score averaged across items, the rate of changed answers, accuracy in both orders, the most common output letter and the population standard deviation of individual seed accuracies. A low change rate alone can reflect consistently wrong answers.

## Further reading

[LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [DPO](https://arxiv.org/abs/2305.18290) · [PPO](https://arxiv.org/abs/1707.06347) · [GRPO](https://arxiv.org/abs/2402.03300) · [MedQA](https://arxiv.org/abs/2009.13081) · [MedMCQA](https://proceedings.mlr.press/v174/pal22a.html)

## Where the adapter enters the computation

Only the last decoding position contributes to the four-way decision. The frozen network supplies the same two vectors to every training arm. The adapter adds a learned correction before normalization.

```mermaid
flowchart TD
    P["Tokenized question and options"] --> F["Frozen transformer"]
    F --> U["Down projection input u"]
    F --> Z["Residual z before RMSNorm"]
    U --> A["Projection A to rank 8"]
    A --> B["Projection B and scale by 2"]
    Z --> S["Add residual and update"]
    B --> S
    S --> N["RMSNorm"]
    N --> H["Four vocabulary rows"]
    H --> D["Distribution over A, B, C, D"]
    D --> L["Training loss"]
    L -.->|"Adapter gradients"| A
    D --> V["Align answer identities"]
    V --> E["Paired evaluation"]
```

The diagram omits PPO's separate value head. Its regression target is the return from the sampled answer. The policy is scored against a frozen reference after supervised initialization. Full training and comparison commands are in the [reproduction guide](reproduce.md).
