"""One-command CPU reproduction. Original questions and weights stay local."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(*args):
    command = [
        sys.executable,
        "-m",
        "clinicalreason.bench." + args[0],
        *map(str, args[1:]),
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def study(root, output, track):
    if output.exists():
        raise FileExistsError("use a new output folder")
    output.mkdir(parents=True)
    flags = (
        ["--tracking", f"sqlite:///{(output / 'study.db').resolve().as_posix()}"]
        if track
        else []
    )
    for name, model, threads in [
        ("qwen", "qwen", 5),
        ("smol", "smol", 4),
        ("smol4", "smol", 3),
    ]:
        folder = output / name
        cache = output / (name + ".pt")
        if name != "smol4":
            run("data", "--model", model, "--root", root)
        run(
            "extract",
            "--root",
            root,
            "--model",
            model,
            "--out",
            cache,
            "--threads",
            threads,
            *(["--nf4"] if name == "smol4" else []),
        )
        run("fit", "--cache", cache, "--out", folder, "--cpu", *flags)
        run("analyze", folder)
        run("verify", folder / "7/grpo", "--root", root)
        if name == "qwen":
            extra = output / "rotated.pt"
            run("rotate", "--cache", cache, "--root", root, "--out", extra)
            run("rotate", "--apply", folder, "--out", extra)
            run("audit", folder, "--flag-from", root)
    run("snapshot", "pack", "--folder", output, "--snapshot", output / "snapshot")
    run("snapshot", "check", "--snapshot", output / "snapshot")


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--out", type=Path, default=Path("runs/reproduction"))
    p.add_argument("--no-tracking", action="store_true")
    a = p.parse_args()
    study(a.root, a.out, not a.no_tracking)
