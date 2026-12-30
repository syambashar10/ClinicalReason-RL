"""Check exported PEFT weights against the cached decision distribution."""

import argparse
import json
from pathlib import Path

import torch

from .data import MODELS, sample
from .extract import letter_ids, load_model


@torch.inference_mode()
def verify(folder, root, limit=16, device="cpu"):
    from peft import PeftModel
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    p = json.loads((folder / "config.json").read_text())
    path = root / MODELS[p["model"]][0].split("/")[-1]
    tok = AutoTokenizer.from_pretrained(
        path, padding_side="left", local_files_only=True
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    labels = letter_ids(tok)
    _, test = sample(root, p["n_train"] // 2, p["n_test"] // 2)
    rows = [
        json.loads(line)
        for line in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    if [x.key for x in test] != [r["id"] for r in rows]:
        raise ValueError("evaluation sample mismatch")
    net = load_model(path, device, p["nf4"])
    if p["method"] != "base":
        net = PeftModel.from_pretrained(
            net, str(folder.resolve()), local_files_only=True
        )
        active = [name for name, _ in net.named_parameters() if "lora_" in name]
        if len(active) != 2 or any(
            f".layers.{p['layer']}.mlp.down_proj." not in name for name in active
        ):
            raise ValueError("unexpected adapter targets")
    net.eval()
    actual = []
    for start in range(0, min(limit, len(test)), 4):
        batch = test[start : min(start + 4, limit)]
        inputs = tok(
            [item.prompt(tok) for item in batch],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(device)
        out = net(**inputs, logits_to_keep=1, use_cache=False)
        actual.append(out.logits[:, -1, labels].float().softmax(1).cpu())
    prob = torch.cat(actual)
    saved = torch.tensor([r["prob"] for r in rows[:limit]])
    diff = (prob - saved).abs()
    metrics = {
        "n": len(prob),
        "agreements": int((prob.argmax(1) == saved.argmax(1)).sum()),
        "mean_abs_error": float(diff.mean()),
        "max_abs_error": float(diff.max()),
    }
    print(json.dumps(metrics))
    if not torch.isfinite(diff).all() or diff.mean() > 0.025:
        raise ValueError("mean absolute probability error exceeds tolerance")
    (folder / "replay.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    verify(args.folder, args.root, args.limit, args.device)
