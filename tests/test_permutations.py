"""The stored decisions should be verifiable without model weights."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from clinicalreason.bench.data import LETTERS, Item
from clinicalreason.bench.permutations import ORDERS, load, metrics, reorder

ROOT = Path("results/exams")
DATA = ROOT / "orders.csv"


def test_identity_round_trip():
    for label in range(4):
        item = Item("medqa", "Stem", ("one", "two", "three", "four"), label)
        positions = []
        for permutation in ORDERS:
            result = reorder(item, permutation)
            assert result.options[result.label] == item.options[label]
            positions.append(result.label)
        assert Counter(positions) == dict.fromkeys(range(4), 6)


def test_follow_up_is_separate_and_complete():
    records = load(DATA)
    main = json.loads(gzip.decompress((ROOT / "qwen.json.gz").read_bytes()))
    main_ids = {
        json.loads(line)["id"] for line in main["7/base/predictions.jsonl"].splitlines()
    }
    assert len(main_ids) == 256
    assert not main_ids.intersection(records)
    assert metrics(records) == {
        "questions": 32,
        "original": 11,
        "cyclic": 3,
        "all": 1,
        "stable": 2,
        "ties": 52,
        "correct": 269,
    }
    rows = [row for group in records.values() for row in group.values()]
    assert Counter(row["slot"] for row in rows) == {
        "A": 165,
        "B": 395,
        "C": 111,
        "D": 97,
    }
    assert Counter(row["slot"] for row in rows if row["choice"] == row["gold"]) == {
        "A": 61,
        "B": 129,
        "C": 38,
        "D": 41,
    }


def test_optimistic_tie_break_cannot_rescue_another_item():
    def among_max(row):
        slot = LETTERS[row["order"].index(row["gold"])]
        return float(row["logit_" + slot]) == max(
            float(row["logit_" + s]) for s in LETTERS
        )

    groups = load(DATA)
    assert sum(all(map(among_max, g.values())) for g in groups.values()) == 1


@pytest.mark.parametrize("failure", ["missing", "repeat", "wrong_slot", "nan"])
def test_bad_evidence_rejected(failure, tmp_path):
    with DATA.open() as stream:
        rows = list(csv.DictReader(stream))[:24]
    if failure == "missing":
        rows.pop()
    elif failure == "repeat":
        rows.append(rows[0])
    elif failure == "nan":
        rows[0]["logit_A"] = "nan"
    else:
        rows[0]["slot"] = LETTERS[(LETTERS.index(rows[0]["slot"]) + 1) % 4]
    path = tmp_path / "bad.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        load(path)
