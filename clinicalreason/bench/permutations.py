"""Follow-up on previously unused MedQA items, using all 24 option orders."""

import argparse
import csv
import itertools
from dataclasses import replace
from pathlib import Path

from .data import LETTERS, MODELS

ORDERS = tuple("".join(seq) for seq in itertools.permutations(LETTERS))
CYCLIC = ("ABCD", "BCDA", "CDAB", "DABC")


def select(root):
    from .audit import POSITIONAL
    from .data import sample

    _, test = sample(root, 128, 256)
    candidates = [item for item in test if item.source == "medqa"][128:]
    eligible = [
        item
        for item in candidates
        if not POSITIONAL.search(" ".join((item.question, *item.options)))
    ]
    if len(eligible) < 32:
        raise ValueError("insufficient held-out questions")
    return eligible[:32]


def reorder(item, order):
    return replace(
        item,
        options=tuple(item.options[LETTERS.index(letter)] for letter in order),
        label=order.index(LETTERS[item.label]),
    )


def generate(root, output):
    import torch
    from transformers import AutoTokenizer

    from .extract import letter_ids, load_model

    torch.set_num_threads(6)
    path = root / MODELS["qwen"][0].split("/")[-1]
    tok = AutoTokenizer.from_pretrained(
        path, padding_side="left", local_files_only=True
    )
    ids = letter_ids(tok)
    net = load_model(path, "cpu")
    items = select(root)
    output.parent.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode(), output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "gold",
                "order",
                "slot",
                "choice",
                "tie",
                "logit_A",
                "logit_B",
                "logit_C",
                "logit_D",
            ]
        )
        for idx, item in enumerate(items):
            prompts = [reorder(item, order).prompt(tok) for order in ORDERS]
            enc = tok(
                prompts, return_tensors="pt", padding=True, add_special_tokens=False
            )
            # Compute the common question prefix once, then branch before the first differing token.
            tokens = enc["input_ids"]
            equal = (tokens == tokens[:1]).all(0)
            split = int((~equal).nonzero()[0])
            if not enc["attention_mask"].all() or split == 0:
                states = net.model(**enc, use_cache=False).last_hidden_state
            else:
                past = net.model(
                    input_ids=tokens[:1, :split], use_cache=True
                ).past_key_values
                past.batch_repeat_interleave(len(prompts))
                states = net.model(
                    input_ids=tokens[:, split:], past_key_values=past, use_cache=True
                ).last_hidden_state
            logits = torch.nn.functional.linear(
                states[:, -1], net.lm_head.weight[ids]
            ).float()
            for order, row in zip(ORDERS, logits, strict=True):
                slot = int(row.argmax())
                tie = int((row == row.max()).sum() > 1)
                writer.writerow(
                    [
                        item.key,
                        LETTERS[item.label],
                        order,
                        LETTERS[slot],
                        order[slot],
                        tie,
                        *row.tolist(),
                    ]
                )
            f.flush()
            print(f"{idx + 1}/{len(items)}", flush=True)


def load(path):
    from math import isfinite

    records = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            order = row["order"]
            scores = [float(row["logit_" + c]) for c in LETTERS]
            if not all(map(isfinite, scores)):
                raise ValueError("non-finite logit")
            pos = scores.index(max(scores))
            if (
                order not in ORDERS
                or row["slot"] != LETTERS[pos]
                or row["choice"] != order[pos]
                or row["gold"] not in LETTERS
                or int(row["tie"]) != int(scores.count(max(scores)) > 1)
            ):
                raise ValueError("inconsistent decision")
            group = records.setdefault(row["id"], {})
            if order in group:
                raise ValueError("duplicate permutation")
            group[order] = row
    if not records:
        raise ValueError("no predictions")
    for group in records.values():
        if set(group) != set(ORDERS) or len({r["gold"] for r in group.values()}) != 1:
            raise ValueError("incomplete or inconsistent question")
    return records


def metrics(records):
    def passes(group, orders):
        return all(group[k]["choice"] == group[k]["gold"] for k in orders)

    groups = list(records.values())
    return {
        "questions": len(groups),
        "original": sum(passes(g, ["ABCD"]) for g in groups),
        "cyclic": sum(passes(g, CYCLIC) for g in groups),
        "all": sum(passes(g, ORDERS) for g in groups),
        "stable": sum(len({r["choice"] for r in g.values()}) == 1 for g in groups),
        "ties": sum(int(r["tie"]) for g in groups for r in g.values()),
        "correct": sum(r["choice"] == r["gold"] for g in groups for r in g.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("sources"))
    parser.add_argument("--output", type=Path, default=Path("results/exams/orders.csv"))
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.generate:
        generate(args.root, args.output)
    print(metrics(load(args.output)))
