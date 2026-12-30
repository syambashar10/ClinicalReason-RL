"""Replay greedy decoding on every saved checkpoint."""

import json
import sys
from pathlib import Path

import torch

from .language import ReferralLM
from .policy import Policy
from .task import split
from .train import evaluate


def replay(folder):
    torch.set_num_threads(1)
    config = json.loads((folder / "run.json").read_text())
    net = ReferralLM() if config.get("language") else Policy()
    test = split()[2]
    count = 0
    for seed in config["seeds"]:
        for method in (
            "sft",
            "continued",
            "ppo",
            "grpo",
            "route_only",
            "preference",
            "balanced",
        ):
            name = folder / f"{seed}-{method}"
            net.load_state_dict(
                torch.load(
                    name.with_suffix(".pt"), map_location="cpu", weights_only=True
                )
            )
            _, predicted = evaluate(net, test)
            saved = json.loads(name.with_suffix(".json").read_text())
            if predicted != saved:
                raise ValueError(f"predictions changed for {name}")
            count += 1
    print(f"{count} checkpoints matched on {len(test)} cases each.")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
