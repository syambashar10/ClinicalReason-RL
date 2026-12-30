"""Pinned inputs and a deterministic, question-disjoint exam sample."""

import argparse
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

MODELS = {
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "smol": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    ),
}
DATA = {
    "medqa": (
        "GBaker/MedQA-USMLE-4-options",
        "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18",
    ),
    "medmcqa": (
        "openlifescienceai/medmcqa",
        "91c6572c454088bf71b679ad90aa8dffcd0d5868",
    ),
}
LETTERS = "ABCD"


def filename(source, train):
    if source == "medqa":
        return f"phrases_no_exclude_{'train' if train else 'test'}.jsonl"
    return f"data/{'train' if train else 'validation'}-00000-of-00001.parquet"


def assets(name):
    for source, (repo, rev) in DATA.items():
        for train in (True, False):
            yield "datasets/" + repo, rev, filename(source, train)
    repo, rev = MODELS[name]
    for f in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ]:
        yield repo, rev, f


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(root, name):
    import requests

    hashes = json.loads(Path(__file__).with_name("assets.json").read_text())
    for repo, revision, file in assets(name):
        path = root / repo.split("/")[-1] / file
        key = path.relative_to(root).as_posix()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
            tmp = path.with_suffix(".part")
            with (
                requests.get(url, stream=True, timeout=(30, 180)) as response,
                tmp.open("wb") as out,
            ):
                response.raise_for_status()
                for block in response.iter_content(1024 * 1024):
                    out.write(block)
            if digest(tmp) != hashes[key]:
                raise ValueError(f"unexpected content for {key}")
            tmp.replace(path)
        if digest(path) != hashes[key]:
            raise ValueError(f"checksum failed for {key}")


@dataclass(frozen=True)
class Item:
    source: str
    question: str
    options: tuple
    label: int

    @property
    def key(self):
        text = unicodedata.normalize("NFKC", self.question).casefold()
        stem = re.sub(r"[^\w]+", "", text)
        return hashlib.sha256(stem.encode()).hexdigest()

    def prompt(self, tokenizer, shift=0):
        opts = self.options[shift:] + self.options[:shift]
        text = (
            self.question
            + "\n"
            + "\n".join(
                f"{letter}. {opt}" for letter, opt in zip(LETTERS, opts, strict=True)
            )
        )
        return tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": "Answer the exam question with one letter: A, B, C, or D.",
                },
                {"role": "user", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )


def read(root, source, train):
    path = root / DATA[source][0].split("/")[-1] / filename(source, train)
    if source == "medqa":
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                yield Item(
                    source,
                    r["question"],
                    tuple(r["options"][k] for k in LETTERS),
                    LETTERS.index(r["answer_idx"]),
                )
    else:
        import pyarrow.parquet as pq

        cols = ["question", "opa", "opb", "opc", "opd", "cop", "choice_type"]
        for block in pq.ParquetFile(path).iter_batches(columns=cols, batch_size=4096):
            for r in block.to_pylist():
                if r["choice_type"] == "single":
                    yield Item(
                        source, r["question"], tuple(r[k] for k in cols[1:5]), r["cop"]
                    )


def sample(root, n_train, n_eval):
    # Keep held-out items first, and exclude all their stems from training.
    seen = set()
    parts = {}
    for train in (False, True):
        for source in DATA:
            rows = {}
            for item in read(root, source, train):
                if (
                    not item.question
                    or not all(item.options)
                    or item.label not in range(4)
                ):
                    continue
                key = item.key
                if (
                    key not in seen
                    and len({v.strip().casefold() for v in item.options}) == 4
                ):
                    rows.setdefault(key, item)
            seen.update(rows)
            count = n_train if train else n_eval
            if len(rows) < count:
                raise ValueError(f"{source}: requested {count}, available {len(rows)}")
            parts[train, source] = [rows[k] for k in sorted(rows)[:count]]

    def interleave(train):
        return [
            x for row in zip(*(parts[train, s] for s in DATA), strict=True) for x in row
        ]

    return interleave(True), interleave(False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, default="qwen")
    p.add_argument("--root", type=Path, default=Path("sources"))
    args = p.parse_args()
    fetch(args.root, args.model)
