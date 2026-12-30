"""Produce an offline scorecard from the archived run files."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from .analyze import ORDER, load
from .permutations import load as load_orders
from .snapshot import GROUPS, SEEDS, unpack


def build(snapshot, destination):
    def rows(filename):
        with (snapshot / filename).open() as f:
            return list(csv.DictReader(f))

    data = {"audit": rows("qwen-audit.csv")}
    followup = load_orders(snapshot / "orders.csv")
    data["followup"] = [
        {
            "id": item[:10],
            "gold": group["ABCD"]["gold"],
            "choices": [
                [r["order"], r["choice"], int(r["tie"])] for r in group.values()
            ],
        }
        for item, group in followup.items()
    ]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        unpack(snapshot, folder)
        for name in GROUPS:
            ids, original, rotated = load(folder / name)
            gold = [r[2] for r in ids]
            assert len(ids) == 256
            data[name] = {
                "scores": rows(name + "-scores.csv"),
                "comparisons": rows(name + "-comparisons.csv"),
                "replay": json.loads(
                    (folder / name / "7/grpo/replay.json").read_text()
                ),
                "cases": {},
                "gold": gold,
                "src": [r[1] for r in ids],
                "keys": [r[0][:10] for r in ids],
            }
            for method in ORDER:
                views = [original[method].mean(0), rotated[method].mean(0)]
                if name == "qwen":
                    extra = np.array(
                        [
                            json.loads(
                                (
                                    folder / name / s / method / "rotations.json"
                                ).read_text()
                            )
                            for s in SEEDS
                        ]
                    )
                    views.extend(extra.mean(0).transpose(1, 0, 2))
                data[name]["cases"][method] = np.stack(views, axis=1).argmax(2).tolist()
    template = Path(__file__).with_name("dashboard.html").read_text()
    destination.write_text(
        template.replace("/*PAYLOAD*/", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    build(Path("results/exams"), Path("docs/scorecard.html"))
