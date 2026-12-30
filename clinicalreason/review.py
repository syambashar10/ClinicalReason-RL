"""Blind pair collection on the rollout partition only."""

import csv
from pathlib import Path

import torch

from .task import ACTIONS, FIELDS, N, features, split


def candidates(i):
    rng = torch.Generator().manual_seed(75 + i)
    return torch.randperm(ACTIONS, generator=rng)[:2].tolist()


def describe(action):
    return f"queue {action // N}, evidence {FIELDS[action % N]}"


def load_pairs(path):
    pool = split()[1]
    diffs = []
    labels = []
    seen = set()
    with open(path, newline="") as f:
        for record in csv.DictReader(f):
            i = int(record["case"])
            if i in seen or not 0 <= i < len(pool):
                raise ValueError("duplicate or invalid case")
            seen.add(i)
            pair = torch.tensor([candidates(i)])
            left, right = features(pool[i : i + 1], pair)[0]
            diffs.append(left - right)
            labels.append({"l": 1.0, "r": 0.0, "t": 0.5}[record["choice"]])
    if not diffs:
        raise ValueError("no reviews")
    return torch.stack(diffs), torch.tensor(labels)


def collect(path):
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "choice"])
        for i, row in enumerate(split()[1]):
            print(dict(zip(FIELDS, row.tolist())))
            left, right = candidates(i)
            print("Left", describe(left), "   Right", describe(right))
            while (
                answer := input("Left / right / tie / skip / quit [l/r/t/s/q] ")
                .strip()
                .lower()
            ) not in ("l", "r", "t", "s", "q"):
                print("Enter one letter.")
            if answer == "q":
                return
            if answer != "s":
                writer.writerow([i, answer])
                f.flush()


if __name__ == "__main__":
    import sys

    collect(Path(sys.argv[1]))
