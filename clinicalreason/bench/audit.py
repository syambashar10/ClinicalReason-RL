"""How much of a result survives when the correct letter changes?"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .analyze import ORDER, load, paired, table
from .data import sample

POSITIONAL = re.compile(
    r"\b(above|below|aforementioned|both [a-d]|either [a-d]|[a-d] (and|or) [a-d]|option [a-d])\b",
    re.IGNORECASE,
)


def summarize(gold, views):
    # All views must already be aligned to the identities of the original answers.
    picks = views.argmax(2)
    stable = (picks == picks[0]).all(0)
    pooled = views.mean(0).argmax(1)
    letters = (picks - np.arange(4)[:, None]) % 4
    fixed = (letters == letters[0]).all(0)
    return dict(
        n=len(gold),
        original=(picks[0] == gold).mean(),
        pooled=(pooled == gold).mean(),
        all_correct=(picks == gold).all(0).mean(),
        stable=stable.mean(),
        same_letter=fixed.mean(),
        **paired(pooled == gold, picks[0] == gold),
    )


def audit(folder):
    ids, orig, rot = load(folder)
    seeds = sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
    source = np.array([s for _, s, _ in ids])
    gold = np.array([g for _, _, g in ids])
    flagged = set(json.loads((folder / "order_sensitive.json").read_text()))
    valid = np.array([i not in flagged for i, _, _ in ids])
    stats = []
    for name in ORDER:
        extra = np.array(
            [
                json.loads((folder / s / name / "rotations.json").read_text())
                for s in seeds
            ]
        )
        if (
            extra.shape != (len(seeds), len(ids), 2, 4)
            or (extra < 0).any()
            or not np.allclose(extra.sum(3), 1)
        ):
            raise ValueError("missing or invalid rotation scores")
        views = np.stack(
            [orig[name].mean(0), rot[name].mean(0), *extra.mean(0).transpose(1, 0, 2)]
        )
        for dataset in sorted(set(source)):
            for scope, mask in [
                ("all", source == dataset),
                ("filtered", (source == dataset) & valid),
            ]:
                stats.append(
                    dict(
                        dataset=dataset,
                        method=name,
                        scope=scope,
                        **summarize(gold[mask], views[:, mask]),
                    )
                )
    table(folder / "audit.csv", stats)
    return stats


def flag(folder, root):
    config = json.loads(next(folder.glob("*/base/config.json")).read_text())
    _, test = sample(root, config["n_train"] // 2, config["n_test"] // 2)
    ids = load(folder)[0]
    if [i[0] for i in ids] != [item.key for item in test]:
        raise ValueError("question IDs changed")
    flagged = [
        item.key
        for item in test
        if POSITIONAL.search(" ".join((item.question, *item.options)))
    ]
    (folder / "order_sensitive.json").write_text(json.dumps(flagged, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--flag-from", type=Path)
    args = p.parse_args()
    if args.flag_from:
        flag(args.folder, args.flag_from)
    audit(args.folder)
