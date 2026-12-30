"""Complete the two missing cyclic permutations for the order sensitivity audit."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .adapter import Adapter
from .data import MODELS, sample
from .extract import extract, load_model


def complete(root, cache_path, out, device, threads):
    from transformers import AutoTokenizer

    cache = torch.load(cache_path, weights_only=True, map_location="cpu")
    path = root / MODELS[cache["model"]][0].split("/")[-1]
    tok = AutoTokenizer.from_pretrained(
        path, padding_side="left", local_files_only=True
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.set_num_threads(threads)
    n = cache["n_test"]
    _, test = sample(root, cache["n_train"] // 2, n // 2)
    if [x.key for x in test] != cache["ids"][-n:]:
        raise ValueError("sample mismatch")
    model = load_model(path, device, cache["nf4"])
    result = extract(model, tok, test + test, [2] * n + [3] * n, cache["batch"])
    result.update(model=cache["model"], nf4=cache["nf4"], layer=cache["layer"])
    torch.save(result, out)


@torch.no_grad()
def apply(folder, path):
    cache = torch.load(path, weights_only=True, map_location="cpu")
    torch.set_num_threads(1)
    for config in sorted(folder.glob("[0-9]*/*/config.json")):
        run = config.parent
        p = json.loads(config.read_text())
        if (p["model"], p["nf4"]) != (cache["model"], cache["nf4"]):
            raise ValueError("wrong model")
        net = Adapter(cache, p["rank"])
        if p["method"] != "base":
            weights = load_file(run / "adapter_model.safetensors")
            for part, linear in [("A", net.a), ("B", net.b)]:
                (weight,) = [
                    v for k, v in weights.items() if k.endswith(f"lora_{part}.weight")
                ]
                linear.weight.copy_(weight)
        probs = net(cache["u"], cache["z"])[0].exp()
        rows = [
            json.loads(line)
            for line in (run / "predictions.jsonl").read_text().splitlines()
        ]
        if [r["id"] for r in rows] * 2 != cache["ids"]:
            raise ValueError("rotation order mismatch")
        aligned = torch.stack(
            [probs[: len(rows)].roll(2, 1), probs[len(rows) :].roll(3, 1)], 1
        )
        (run / "rotations.json").write_text(json.dumps(aligned.tolist()) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--cache", type=Path, default=Path("runs/qwen.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/rotated.pt"))
    p.add_argument("--apply", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=5)
    args = p.parse_args()
    if args.apply:
        apply(args.apply, args.out)
    else:
        complete(args.root, args.cache, args.out, args.device, args.threads)
