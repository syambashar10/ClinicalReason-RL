"""Cache frozen activations for last-projection adapter training."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .data import LETTERS, MODELS, sample


def letter_ids(tok):
    ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != 4:
        raise ValueError("expected distinct single-token labels")
    return [row[0] for row in ids]


def load_model(path, device, nf4=False):
    from transformers import AutoModelForCausalLM

    options = {"dtype": torch.bfloat16, "local_files_only": True}
    if nf4:
        from transformers import BitsAndBytesConfig

        options.update(
            device_map={"": str(device)},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
    model = AutoModelForCausalLM.from_pretrained(path, **options)
    return (model if nf4 else model.to(device)).eval()


@torch.no_grad()
def extract(model, tok, items, shifts, batch_size):
    # The final down projection is followed only by a residual add, RMSNorm
    # and the vocabulary projection. A low-rank update adds directly to z.
    device = next(model.parameters()).device
    decoder = model.model
    hit = {}

    def capture(key):
        def hook(module, inputs):
            hit[key] = inputs[0][:, -1].detach().clone().cpu()

        return hook

    hooks = [
        decoder.layers[-1].mlp.down_proj.register_forward_pre_hook(capture("u")),
        decoder.norm.register_forward_pre_hook(capture("z")),
    ]
    ids = letter_ids(tok)
    prompts = [item.prompt(tok, k) for item, k in zip(items, shifts, strict=True)]
    encoded = tok(prompts, add_special_tokens=False, padding=False)["input_ids"]
    order = sorted(range(len(items)), key=lambda i: len(encoded[i]))
    if len(encoded[order[-1]]) > model.config.max_position_embeddings:
        raise ValueError("prompt exceeds context window")
    batches = []
    start = perf_counter()
    try:
        for step in range(0, len(items), batch_size):
            idx = order[step : step + batch_size]
            inputs = tok.pad(
                {"input_ids": [encoded[i] for i in idx]},
                padding=True,
                return_tensors="pt",
            ).to(device)
            states = decoder(**inputs, use_cache=False).last_hidden_state[:, -1]
            logits = torch.nn.functional.linear(states, model.lm_head.weight[ids])
            batches.append((hit["u"], hit["z"], logits.float().cpu()))
            if step == 0 or (step // batch_size + 1) % 10 == 0:
                print(
                    f"{step + len(idx)}/{len(items)}  {perf_counter() - start:.1f}s",
                    flush=True,
                )
    finally:
        for hook in hooks:
            hook.remove()
    inv = torch.tensor(order).argsort()
    u, z, base = [torch.cat(v)[inv] for v in zip(*batches, strict=True)]
    return {
        "u": u,
        "z": z,
        "base": base,
        "head": model.lm_head.weight[ids].detach().float().cpu(),
        "norm": decoder.norm.weight.detach().float().cpu(),
        "eps": decoder.norm.variance_epsilon,
        "label": torch.tensor(
            [(v.label - k) % 4 for v, k in zip(items, shifts, strict=True)]
        ),
        "ids": [v.key for v in items],
        "source": [v.source for v in items],
        "tokens": sum(map(len, encoded)),
        "seconds": perf_counter() - start,
    }


def run(args):
    from transformers import AutoTokenizer

    torch.set_num_threads(args.threads)
    path = args.root / MODELS[args.model][0].split("/")[-1]
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train, test = sample(args.root, args.train, args.test)
    model = load_model(path, args.device, args.nf4)
    cache = extract(
        model,
        tok,
        train + test + test,
        [0] * (len(train) + len(test)) + [1] * len(test),
        args.batch,
    )
    cache.update(
        n_train=len(train),
        n_test=len(test),
        model=args.model,
        nf4=args.nf4,
        layer=model.config.num_hidden_layers - 1,
        revision=MODELS[args.model][1],
        batch=args.batch,
        threads=args.threads,
        device=args.device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.out)
    print(
        json.dumps({k: v for k, v in cache.items() if isinstance(v, (int, float, str))})
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--model", choices=MODELS, default="qwen")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--train", type=int, default=128, help="items per dataset")
    p.add_argument("--test", type=int, default=128, help="items per dataset")
    p.add_argument("--out", type=Path, default=Path("runs/qwen.pt"))
    run(p.parse_args())
