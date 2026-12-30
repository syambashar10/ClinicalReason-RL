"""Package only anonymous scores in Git and rebuild them without model downloads."""

import argparse
import contextlib
import gzip
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from .analyze import ORDER, analyze
from .audit import audit

GROUPS = ("qwen", "smol", "smol4")
SEEDS = ("7", "19", "43")


def entries(name):
    for seed in SEEDS:
        for method in ORDER:
            for entry in ["config.json", "loss.json", "predictions.jsonl"]:
                yield f"{seed}/{method}/{entry}"
            if name == "qwen":
                yield f"{seed}/{method}/rotations.json"
        if seed == "7":
            yield f"{seed}/grpo/replay.json"
    if name == "qwen":
        yield "order_sensitive.json"


def pack(inputs, snapshot):
    snapshot.mkdir(exist_ok=True, parents=True)
    for name in GROUPS:
        data = {key: (inputs / name / key).read_text() for key in entries(name)}
        archive = snapshot / (name + ".json.gz")
        archive.write_bytes(
            gzip.compress(json.dumps(data).encode(), compresslevel=9, mtime=0)
        )
        for table in ["scores", "comparisons"] + (["audit"] if name == "qwen" else []):
            filename = table + ".csv"
            (snapshot / f"{name}-{filename}").write_text(
                (inputs / name / filename).read_text()
            )


def unpack(snapshot, folder):
    for name in GROUPS:
        packed = json.loads(
            gzip.decompress((snapshot / (name + ".json.gz")).read_bytes())
        )
        for key in entries(name):
            destination = folder / name / key
            destination.parent.mkdir(exist_ok=True, parents=True)
            destination.write_text(packed[key])


def check(snapshot):
    import csv

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        unpack(snapshot, folder)
        for name in GROUPS:
            run = folder / name
            with contextlib.redirect_stdout(io.StringIO()):
                analyze(run)
                if name == "qwen":
                    audit(run)
            for filename in run.glob("*.csv"):
                if filename.name == "errors.csv":
                    continue
                expected = snapshot / (name + "-" + filename.name)
                with expected.open() as a, filename.open() as b:
                    for row, other in zip(csv.reader(a), csv.reader(b), strict=True):
                        for x, y in zip(row, other, strict=True):
                            if x != y and not np.isclose(
                                float(x), float(y), rtol=1e-6, atol=1e-9
                            ):
                                raise ValueError(f"{filename.name}: {x} != {y}")
            print(name, "matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pack", "unpack", "check"])
    parser.add_argument("--snapshot", type=Path, default=Path("results/exams"))
    parser.add_argument("--folder", type=Path, default=Path("runs/final"))
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.folder, args.snapshot)
    elif args.action == "unpack":
        if args.folder.exists():
            raise FileExistsError("select a new --folder to avoid replacing runs")
        unpack(args.snapshot, args.folder)
    else:
        check(args.snapshot)
