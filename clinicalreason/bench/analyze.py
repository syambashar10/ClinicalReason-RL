"""Case-paired inference. Each question contributes exactly once per comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ORDER = ["base", "sft", "continued", "dpo", "ppo", "grpo", "grpo_no_kl", "grpo_uniform"]


def holm(p):
    order = np.argsort(p)
    q = np.empty(len(p))
    q[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return q


def paired(a, b):
    delta = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(2026)
    lo, hi = np.quantile(
        rng.choice(delta, size=(10000, len(a))).mean(1), [0.025, 0.975]
    )
    win = int((delta > 0).sum())
    loss = int((delta < 0).sum())
    return {
        "delta": float(delta.mean()),
        "low": float(lo),
        "high": float(hi),
        "wins": win,
        "losses": loss,
        "p": binomtest(win, win + loss).pvalue if win + loss else 1.0,
    }


def load(folder):
    ids = None
    original = {}
    rotated = {}
    seeds = sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
    if not seeds:
        raise ValueError("no seed folders")
    for name in ORDER:
        scores = []
        rotated_scores = []
        for seed in seeds:
            path = folder / seed / name / "predictions.jsonl"
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            key = [(r["id"], r["source"], r["gold"]) for r in rows]
            if ids is None:
                ids = key
                if len({k[0] for k in ids}) != len(ids):
                    raise ValueError("duplicate item")
            if key != ids:
                raise ValueError(f"item misalignment in {path}")
            for field, dest in [("prob", scores), ("rotated", rotated_scores)]:
                prob = np.asarray([r[field] for r in rows])
                if (
                    prob.shape != (len(rows), 4)
                    or (prob < 0).any()
                    or not np.allclose(prob.sum(1), 1, atol=1e-5)
                ):
                    raise ValueError("invalid probabilities")
                dest.append(prob)
        original[name] = np.stack(scores)
        rotated[name] = np.stack(rotated_scores)
    return ids, original, rotated


def table(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyze(folder):
    ids, original, rotated = load(folder)
    source = np.array([s for _, s, _ in ids])
    y = np.array([g for _, _, g in ids])
    scores = []
    tests = []
    failures = []
    for dataset in sorted(set(source)):
        mask = source == dataset
        gold = y[mask]
        correct = {}
        for name in ORDER:
            prob = original[name][:, mask].mean(0)
            pred = prob.argmax(1)
            after = rotated[name][:, mask].mean(0).argmax(1)
            correct[name] = pred == gold
            counts = np.bincount(pred, minlength=4)
            acc = correct[name].mean()
            interval = binomtest(int(correct[name].sum()), len(gold)).proportion_ci(
                method="wilson"
            )
            scores.append(
                {
                    "dataset": dataset,
                    "method": name,
                    "n": len(gold),
                    "accuracy": acc,
                    "low": interval.low,
                    "high": interval.high,
                    "macro_recall": np.mean(
                        [(pred[gold == v] == v).mean() for v in np.unique(gold)]
                    ),
                    "brier": np.square(prob - np.eye(4)[gold]).sum(1).mean(),
                    "changed": (pred != after).mean(),
                    "both": ((pred == gold) & (after == gold)).mean(),
                    "peak_share": counts.max() / len(gold),
                    "most_frequent": "ABCD"[counts.argmax()],
                    "seed_sd": (original[name][:, mask].argmax(2) == gold)
                    .mean(1)
                    .std(),
                }
            )
            for j, index in enumerate(np.flatnonzero(mask)):
                if pred[j] != gold[j] or after[j] != pred[j]:
                    failures.append(
                        {
                            "dataset": dataset,
                            "method": name,
                            "id": ids[index][0],
                            "gold": int(gold[j]),
                            "prediction": int(pred[j]),
                            "after_rotation": int(after[j]),
                            "confidence": round(float(prob[j].max()), 6),
                        }
                    )
        for name in ["dpo", "ppo", "grpo"]:
            tests.append(
                dict(
                    dataset=dataset,
                    method=name,
                    control="continued",
                    **paired(correct[name], correct["continued"]),
                )
            )
    for test, q in zip(tests, holm([t["p"] for t in tests]), strict=True):
        test["p_holm"] = q
    table(folder / "scores.csv", scores)
    table(folder / "comparisons.csv", tests)
    if failures:
        table(folder / "errors.csv", failures)
    for s in scores:
        print(
            f"{s['dataset']:8} {s['method']:11} {s['accuracy']:6.1%}  changed {s['changed']:6.1%}  peak {s['most_frequent']} {s['peak_share']:.1%}"
        )
    return scores, tests


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    analyze(p.parse_args().folder)
