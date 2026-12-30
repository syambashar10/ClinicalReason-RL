"""Build GitHub-ready SVG figures offline from the published probabilities."""

import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analyze import load
from .permutations import ORDERS
from .permutations import load as load_orders
from .snapshot import SEEDS, unpack

INK = "#102439"
TEAL = "#007668"
MINT = "#75f4cd"
GOLD = "#ffc67b"
PALE = "#f5f8f9"
GREY = "#506275"


class Figure:
    def __init__(self, title, height, color=PALE):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}" role="img"><title>{escape(title)}</title>'
        ]
        self.rect(0, 0, 1120, height, color, 16)

    def rect(self, x, y, w, h, fill, r=0, stroke="none", width=1):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'
        )

    def label(
        self, x, y, value, size=18, color=INK, bold=400, align="start", mono=False
    ):
        font = "Consolas,monospace" if mono else "Arial,Helvetica,sans-serif"
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" text-anchor="{align}" font-weight="{bold}" fill="{color}">{escape(str(value))}</text>'
        )

    def path(self, d, color, width=2):
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def save(self, name):
        Path("docs/figures", name + ".svg").write_text(
            "\n".join([*self.parts, "</svg>"]) + "\n"
        )


def banner(ids, answers):
    i = next(k for k, t in enumerate(ids) if t[0].startswith("051922faaa"))
    assert ids[i][2] == 1 and answers[:, i].tolist() == [1, 2, 3, 0]
    f = Figure(
        "Qwen chose the second position in all four orders of MedQA question 23.",
        314,
        "#0b1c2c",
    )
    f.label(44, 53, "MODEL EVALUATION    /    MEDICAL EXAMS", 16, MINT, 700, mono=True)
    f.label(41, 136, "ClinicalReason-RL", 62, "white", 700)
    f.label(44, 184, "Does the answer change when the choices move?", 23, "#d4e2eb")
    f.path("M44 222H596", "#304457", 1)
    f.label(44, 265, "Qwen2.5   ×   SmolLM2", 19, "white", 700)
    f.label(319, 265, "MedQA    /    MedMCQA", 18, "#bed2e2")
    f.path("M649 33V281", "#344b5d", 1)
    f.label(686, 47, "MEDQA    /    QUESTION 23", 15, MINT, 700, mono=True)
    for k in range(4):
        f.label(686, 93 + k * 45, "Order " + str(k + 1), 17, "#c2d5e1")
        for j in range(4):
            x = 791 + 73 * j
            y = 68 + k * 45
            identity = (j + k) % 4
            chosen = identity == answers[k, i]
            f.rect(
                x,
                y,
                58,
                37,
                MINT if identity == 1 else "#1e3448",
                7,
                GOLD if chosen else "none",
                3,
            )
            f.label(
                x + 29,
                y + 25,
                "ABCD"[identity],
                20,
                INK if identity == 1 else "white",
                700,
                "middle",
            )
    f.rect(687, 267, 17, 14, MINT, 3)
    f.label(714, 280, "Correct option", 16, "#c2d5e1")
    f.rect(881, 267, 17, 14, "none", 3, GOLD, 2)
    f.label(908, 280, "Model pick", 16, "#c2d5e1")
    f.save("order")


def matrix(ids, answers):
    f = Figure("Correctness on four cyclic orders of 128 MedQA questions", 390)
    f.label(38, 45, "Which answers held up?", 29, INK, 700)
    f.label(
        38,
        79,
        "One column per question, sorted by the number of correct answers across four orders.",
        18,
        GREY,
    )
    mask = np.array([r[1] == "medqa" for r in ids])
    truth = np.array([r[2] for r in ids])[mask]
    correct = answers[:, mask] == truth[None, :]
    indices = sorted(
        range(len(truth)),
        key=lambda i: (-int(correct[:, i].sum()), tuple(-correct[:, i].astype(int)), i),
    )
    for k in range(4):
        f.label(38, 133 + 35 * k, "ABCDABCD"[k : k + 4], 17, GREY, 700, mono=True)
        for j, i in enumerate(indices):
            f.rect(
                108 + 7 * j,
                114 + 35 * k,
                5.6,
                26,
                TEAL if correct[k, i] else "#d6dfe6",
                1,
            )
        f.label(
            1079, 133 + 35 * k, f"{int(correct[k].sum())} / 128", 18, INK, 700, "end"
        )
    for n, color in [
        (4, TEAL),
        (3, "#436380"),
        (2, "#436380"),
        (1, "#436380"),
        (0, "#8295a6"),
    ]:
        x = 108 + 7 * int((correct.sum(0) > n).sum())
        width = 7 * int((correct.sum(0) == n).sum()) - 2
        f.rect(x, 258, width, 4, color, 1)
        f.label(x + width / 2, 287, f"{n}/4", 16, color, 700, "middle", True)
    f.path("M38 306H1082", "#d2dce3", 1)
    for x, n, title in [
        (38, 4, "right every time"),
        (407, -1, "right in some orders"),
        (808, 0, "never right"),
    ]:
        counts = correct.sum(0)
        count = (
            int(((counts > 0) & (counts < 4)).sum())
            if n < 0
            else int((counts == n).sum())
        )
        f.label(x, 359, str(count), 35, TEAL if n == 4 else INK, 700)
        f.label(x + 59, 357, title, 19, GREY)
    f.save("stability")


def exhaustive():
    groups = load_orders(Path("results/exams/orders.csv"))
    f = Figure("All 24 permutations on 32 additional MedQA questions", 627)
    f.label(36, 47, "All 24 option orders", 30, INK, 700)
    f.label(
        36,
        81,
        "One row per question. Within each group, the correct option appears in the same position.",
        18,
        GREY,
    )
    f.label(38, 125, "ID", 15, GREY, 700, mono=True)
    for k in range(4):
        f.label(
            228 + 224 * k, 125, "Correct letter " + "ABCD"[k], 17, TEAL, 700, "middle"
        )
    for i, group in enumerate(groups.values()):
        first = group["ABCD"]
        gold = first["gold"]
        orders = sorted(ORDERS, key=lambda s: s.index(gold))
        f.label(38, 149 + 13 * i, first["id"][:6], 11, GREY, 400, mono=True)
        for j, o in enumerate(orders):
            row = group[o]
            f.rect(
                121 + j * 35 + (j // 6) * 14,
                139 + i * 13,
                32,
                10,
                TEAL if row["choice"] == gold else "#d7dfe6",
                1,
            )
        f.label(
            1082,
            149 + 13 * i,
            str(sum(r["choice"] == gold for r in group.values())),
            12,
            INK,
            700,
            "end",
            True,
        )
    f.label(1082, 125, "Hits", 14, GREY, 700, "end")
    f.rect(39, 585, 22, 11, TEAL, 2)
    f.label(72, 596, "Correct", 16)
    f.rect(175, 585, 22, 11, "#d7dfe6", 2)
    f.label(209, 596, "Incorrect", 16)
    f.label(
        1080, 596, "Qwen2.5-0.5B-Instruct   /   768 decisions", 16, GREY, 400, "end"
    )
    f.save("permutations")


def build():
    with TemporaryDirectory() as tmp:
        unpack(Path("results/exams"), Path(tmp))
        folder = Path(tmp) / "qwen"
        ids, orig, rot = load(folder)
        extra = np.array(
            [
                json.loads((folder / s / "base/rotations.json").read_text())
                for s in SEEDS
            ]
        )
        views = np.stack(
            [
                orig["base"].mean(0),
                rot["base"].mean(0),
                *extra.mean(0).transpose(1, 0, 2),
            ]
        )
        banner(ids, views.argmax(2))
        matrix(ids, views.argmax(2))
        exhaustive()


if __name__ == "__main__":
    build()
