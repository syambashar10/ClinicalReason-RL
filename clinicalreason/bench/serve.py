"""Batch scoring with vLLM in a separate GPU environment."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .data import MODELS, sample
from .extract import letter_ids


def main(args):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    config = json.loads((args.folder / "config.json").read_text())
    if config["nf4"]:
        raise ValueError("This runner is for BF16 adapters. Use verify for NF4.")
    path = args.root / MODELS[config["model"]][0].split("/")[-1]
    use_adapter = config["method"] != "base"
    engine = LLM(
        model=str(path.resolve()),
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        enable_lora=use_adapter,
        enable_prefix_caching=True,
        max_model_len=2048,
        max_num_seqs=args.batch,
    )
    tok = engine.get_tokenizer()
    allowed = letter_ids(tok)
    params = SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=allowed)
    request = (
        LoRARequest("exam", 1, str(args.folder.resolve())) if use_adapter else None
    )
    _, test = sample(args.root, config["n_train"] // 2, config["n_test"] // 2)
    prompts = [item.prompt(tok) for item in test]
    saved = [
        json.loads(s)
        for s in (args.folder / "predictions.jsonl").read_text().splitlines()
    ]
    if [r["id"] for r in saved] != [x.key for x in test]:
        raise ValueError("mismatched evaluation records")
    start = perf_counter()
    outputs = engine.generate(prompts, params, lora_request=request, use_tqdm=False)
    elapsed = perf_counter() - start
    results = []
    for row, out in zip(saved, outputs, strict=True):
        answer = allowed.index(out.outputs[0].token_ids[0])
        results.append(
            {
                "id": row["id"],
                "answer": answer,
                "gold": row["gold"],
                "matches_cache": answer == row["prob"].index(max(row["prob"])),
            }
        )
    report = {
        "elapsed": elapsed,
        "items_per_second": len(results) / elapsed,
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("runs/vllm.json"))
    main(p.parse_args())
