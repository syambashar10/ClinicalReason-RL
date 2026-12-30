"""Recompute all decisions from saved action IDs before rendering the report."""

import csv
import json
import statistics
import sys
from pathlib import Path

import torch

from .task import N, split, target, verify
from .train import needs_history


def render(folder):
    torch.set_num_threads(1)
    seeds = json.loads((folder / "run.json").read_text())["seeds"]
    x = split()[2]
    levels = target(x).values
    rise = needs_history(x)
    records = {}
    predictions = {}
    for seed in seeds:
        predictions[seed] = {}
        with (folder / f"scores-{seed}.csv").open() as stream:
            for row in csv.DictReader(stream):
                method = row["method"]
                actions = torch.tensor(
                    json.loads((folder / f"{seed}-{method}.json").read_text())
                )
                joint = verify(x, actions[:, None]).flatten().float()
                route = actions // N
                metrics = [
                    joint,
                    (route == levels).float(),
                    (route < levels).float(),
                    joint[rise],
                    joint[~rise],
                ]
                values = [a.mean().item() for a in metrics]
                for key, v in zip(
                    ["joint", "route", "under", "rise", "other"], values, strict=True
                ):
                    if abs(v - float(row[key])) > 1e-6:
                        raise ValueError(f"inconsistent {key} on {method}, seed {seed}")
                records.setdefault(method, []).append(values)
                predictions[seed][method] = actions.tolist()
    lines = [
        "| Method | Joint | Queue | Too low | History needed | Other |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for method, rows in records.items():
        cells = [
            f"{statistics.mean(col) * 100:.2f}%" for col in zip(*rows, strict=True)
        ]
        lines.append("| " + " | ".join([method, *cells]) + " |")
    table = "\n".join(lines) + "\n"
    (folder / "summary.md").write_text(table)
    print(table)
    template = Path(__file__).with_name("viewer.html").read_text()
    data = json.dumps([x.tolist(), predictions], separators=(",", ":"))
    (folder / "index.html").write_text(template.replace("/*DATA*/", data))


if __name__ == "__main__":
    render(Path(sys.argv[1]))
